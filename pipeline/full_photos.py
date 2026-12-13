"""Step 4 of the full-Detroit map: download, crop, filter and embed the selected photos.

Reads data/detroit_full/selection.csv (selection_pilot.csv with --pilot) from full_select.py.
Works in chunks of chunk_size photos, in the selection order (rank by rank):
  1. Size guard: before each chunk, stop cleanly ("SIZE CAP REACHED") if data/detroit_full/ +
     data/export/images/ would pass 10 GB with this chunk, or /home has under 20 GB free.
  2. Fresh image links from the Graph API (batch ?ids=, download_photos.get_links_batch).
     The token only goes to graph.mapillary.com, in the Authorization header.
     The next chunk's links are fetched while the current chunk is processed.
  3. n_download_threads threads download the thumb_2048 images from the CDN (no token, no
     auth header); worker processes (n_workers) crop them exactly like download_photos.py (pano: perspective view along the
     road, pitch -10, FOV 70, bottom trim 0.35, top trim 0.30; flats: sky / hood trim, 4:3),
     then run the cheap quality filter (quality.py). The 768 px crop only lives in memory
     (it is JPEG-encoded and decoded once, like the saved file the model was trained on).
  4. On the GPU: CLIP ViT-L/14 features like features.py (384 px crop squashed to 224) and
     features_tiles.py (6 road tiles of the 768 crop, averaged), plus the upside-down copy for the
     CLIP quality check (quality_clip.py rule: clip_score, upside_score, clip_ok).
Kept on disk (all under data/detroit_full/):
  crops/<image_id>.jpg     the 384 px crop (for the map's photo strip), only for rank < keep_crops_rank
  features/part_<n>.npz    image_id, global (n, 768) and tile mean (n, 768), float16
  manifest.csv             one row per photo: crop info, quality scores, CLIP check, status
No raw downloads, no 768 px crops, no contact sheets.

Stop and re-run at any time: photos already in the manifest are skipped.
Stops if the API keeps failing (auth errors, several failed link batches in a row).

Run:  ~/.venvs/road-eval/bin/python pipeline/full_photos.py [--pilot] [--keep-crops-rank N]
"""
import os
import io
import sys
import csv
import time
import math
import argparse
import threading
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image
from dotenv import load_dotenv

import full_common as fc
import quality
import download_photos as dp

sys.path.append(str(fc.project_dir / "pipeline" / "model"))

chunk_size = 400
n_workers = 8          # processes for cropping and the cheap filter
n_download_threads = 8  # parallel CDN downloads
gpu_batch = 32          # photos per GPU batch (x 8 images each)
link_batch = 50
max_link_fails = 3      # link batches failing in a row -> stop
est_bytes_per_photo = 40000  # first guess for the size guard, replaced by the measured value

crop_dir = fc.full_dir / "crops"
feat_dir = fc.full_dir / "features"
manifest_path = fc.full_dir / "manifest.csv"
manifest_columns = (["segment_id", "rank", "image_id", "captured_at", "is_pano", "compass_angle",
                     "computed_compass_angle", "heading_source", "road_bearing", "crop_yaw",
                     "distance_m", "real_width"]
                    + ["q_" + name for name in quality.score_names]
                    + ["quality_ok", "quality_reason", "clip_score", "upside_score", "clip_reason",
                       "clip_ok", "crop_kept", "status"])
crop_settings = {"pitch": dp.pano_pitch, "fov": dp.pano_fov, "pano_top": dp.pano_top_trim,
                 "pano_trim": dp.pano_bottom_trim, "flat_top": dp.flat_top_drop,
                 "flat_bottom": dp.flat_bottom_trim}

log = fc.make_logger("full_photos")


# ---------- worker process: download + crop + cheap filter ----------

def jpeg_roundtrip(img):
    """Encode as JPEG (quality 90, like the saved files) and decode again. Returns (image, bytes)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=dp.jpeg_quality)
    data = buf.getvalue()
    return Image.open(io.BytesIO(data)).convert("RGB"), data


thread_data = threading.local()  # one keep-alive CDN session per download thread (no auth header)


def download(task):
    """Download thread: fetch the image bytes from the CDN into task["content"]
    (None and task["error"] if it failed)."""
    session = getattr(thread_data, "session", None)
    if session is None:
        session = requests.Session()
        thread_data.session = session
    task["content"] = None
    task["error"] = None
    for attempt in range(1, dp.max_tries + 1):
        try:
            r = session.get(task["url"], timeout=dp.request_timeout)
        except requests.RequestException as err:
            task["error"] = "download network error (" + type(err).__name__ + ")"
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            task["content"] = r.content
            return task
        task["error"] = "download HTTP " + str(r.status_code)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        break
    return task


def work(task):
    """Worker process. task: dict with the selection row plus url, is_pano, compass, computed and
    the downloaded content. Returns (task, result dict or None, skip reason or None, retry_later)."""
    content = task.pop("content")
    if content is None:
        return task, None, task["error"], True
    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        return task, None, "bad image data", False

    crop = crop_settings
    heading_compass, source = dp.choose_compass(task["compass"], task["computed"])
    road_bearing = float(task["road_bearing"])
    score_size = None
    crop_yaw = ""
    real_w = ""
    if task["is_pano"]:
        w, h = img.size
        if abs(w / h - 2) > 0.05:
            return task, None, "pano not 2:1", False
        heading = dp.pano_heading(road_bearing, heading_compass)
        yaw = (heading - heading_compass + 180) % 360 - 180
        view = dp.crop_pano(img, yaw, crop["pitch"], crop["fov"], crop["pano_top"], crop["pano_trim"],
                            dp.big_size[0], dp.big_size[1])
        crop_yaw = round(yaw, 1)
        real_w = int(round(w * dp.pano_view_fov(crop["fov"], crop["pano_top"], crop["pano_trim"]) / 360))
        if real_w < quality.work_size[0]:
            score_size = (real_w, int(round(real_w * 3 / 4)))
    else:
        view = dp.crop_normal(img, crop["flat_top"], crop["flat_bottom"]).resize(dp.big_size, Image.LANCZOS)

    scores = quality.score_image(view, score_size)
    ok, reason = quality.judge(scores)
    big, _ = jpeg_roundtrip(view)
    small, small_bytes = jpeg_roundtrip(view.resize(dp.small_size, Image.LANCZOS))
    # model inputs (uint8): the 384 crop squashed to 224 (features.py) + 6 road tiles (features_tiles.py)
    arrays = [np.asarray(small.resize((224, 224), Image.BICUBIC), dtype=np.uint8)]
    for ty in [230, 352]:
        for tx in [0, 272, 544]:
            arrays.append(np.asarray(big.crop((tx, ty, tx + 224, ty + 224)), dtype=np.uint8))
    result = {"source": source, "crop_yaw": crop_yaw, "real_width": real_w, "scores": scores,
              "quality_ok": ok, "quality_reason": reason, "jpeg": small_bytes,
              "inputs": np.stack(arrays)}
    return task, result, None, False


# ---------- GPU ----------

class Embedder:
    def __init__(self):
        import torch
        import features
        import quality_clip
        self.torch = torch
        self.qc = quality_clip
        self.model, tokenizer = features.load_clip("cuda")
        bad_names = list(quality_clip.bad_prompts.keys())
        prompts = (quality_clip.good_prompts + [quality_clip.bad_prompts[n] for n in bad_names]
                   + quality_clip.upside_prompts)
        with torch.no_grad():
            t = self.model.encode_text(tokenizer(prompts).to("cuda"))
            t = t / t.norm(dim=-1, keepdim=True)
        self.text = t.float().cpu().numpy()
        self.bad_names = bad_names
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

    def embed(self, inputs):
        """inputs: (B, 7, 224, 224, 3) uint8. Returns global, flipped global, tile mean (float32)."""
        torch = self.torch
        b = inputs.shape[0]
        x = torch.from_numpy(inputs).to("cuda").view(b * 7, 224, 224, 3).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        x = x.view(b, 7, 3, 224, 224)
        glob = x[:, 0]
        flipped = torch.flip(glob, dims=[2])  # upside down (top <-> bottom)
        tiles = x[:, 1:].reshape(b * 6, 3, 224, 224)
        batch = torch.cat([glob, flipped, tiles]).half()
        with torch.no_grad():
            emb = self.model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.float().cpu().numpy()
        g = emb[:b]
        f = emb[b:2 * b]
        t = emb[2 * b:].reshape(b, 6, -1)
        t = t / np.linalg.norm(t, axis=2, keepdims=True)
        return g, f, t.mean(axis=1)

    def clip_quality(self, feats, flipped):
        """Same scores and rule as quality_clip.py (score_all + main)."""
        qc = self.qc
        t = self.text
        n_good = len(qc.good_prompts)
        n_bad = len(self.bad_names)
        logits = 100.0 * feats @ t[:n_good + n_bad].T
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p = p / p.sum(axis=1, keepdims=True)
        score = p[:, :n_good].sum(axis=1)
        top_bad = []
        for k in p[:, n_good:].argmax(axis=1):
            top_bad.append(self.bad_names[k])
        up_text = t[-2]
        normal_text = t[-1]
        upside = 100.0 * ((feats @ up_text - feats @ normal_text) - (flipped @ up_text - flipped @ normal_text))
        out = []
        for s, bad, u in zip(score, top_bad, upside):
            upside_flag = u > qc.upside_limit
            soft_fail = s < qc.soft_threshold and bad != "car_ahead"
            ok = s >= qc.threshold and not soft_fail and not upside_flag
            if ok:
                reason = "ok"
            elif upside_flag:
                reason = "upside_down"
            else:
                reason = bad
            out.append((round(float(s), 4), round(float(u), 3), reason, bool(ok)))
        return out


# ---------- manifest ----------

def read_done():
    done = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            for row in csv.DictReader(f):
                done.add(row["image_id"])
    return done


def append_rows(rows):
    new_file = not manifest_path.exists()
    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def skip_row(task, reason):
    row = {c: "" for c in manifest_columns}
    for c in ["segment_id", "rank", "image_id", "captured_at", "is_pano", "road_bearing", "distance_m"]:
        row[c] = task[c]
    row["status"] = reason
    return row


def next_part_number():
    feat_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in feat_dir.glob("part_*.npz"):
        n = max(n, int(p.stem.split("_")[1]) + 1)
    return n


# ---------- links ----------

def fetch_links(rows, token):
    """image_id -> link info for a chunk. Returns (links, number of failed batches, auth_error)."""
    links = {}
    failed = 0
    for start in range(0, len(rows), link_batch):
        ids = [r["image_id"] for r in rows[start:start + link_batch]]
        got, error = dp.get_links_batch(ids, token)
        if error is not None:
            failed += 1
            if error in ("HTTP 401", "HTTP 403"):
                return links, failed, True
            continue
        links.update(got)
    return links, failed, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--keep-crops-rank", type=int, default=99,
                        help="keep the 384 px crop only for photos with rank below this")
    parser.add_argument("--max-photos", type=int, default=0, help="stop after this many (0 = all)")
    args = parser.parse_args()

    name = "selection_pilot.csv" if args.pilot else "selection.csv"
    sel = pd.read_csv(fc.full_dir / name, dtype={"image_id": str, "segment_id": str,
                                                 "compass_angle": str, "computed_compass_angle": str})
    sel = sel.fillna("")
    done = read_done()
    todo = [r for r in sel.to_dict("records") if r["image_id"] not in done]
    if args.max_photos:
        todo = todo[:args.max_photos]
    log(f"Start (pid {os.getpid()}, pilot={args.pilot}, keep crops for rank < {args.keep_crops_rank}): "
        f"{len(sel)} selected, {len(sel) - len(todo)} already done, {len(todo)} to do")
    if not todo:
        return

    # worker processes first (fork before CUDA starts)
    pool = multiprocessing.get_context("fork").Pool(n_workers)

    load_dotenv(fc.project_dir / ".env")
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        log("MAPILLARY_TOKEN not found. Stopping.")
        sys.exit(1)
    dp.log_path = fc.log_dir / "full_photos.log"  # download_photos.log() writes here if it is used
    embedder = Embedder()
    crop_dir.mkdir(parents=True, exist_ok=True)
    part_no = next_part_number()

    chunks = [todo[k:k + chunk_size] for k in range(0, len(todo), chunk_size)]
    link_pool = ThreadPoolExecutor(max_workers=1)
    download_pool = ThreadPoolExecutor(max_workers=n_download_threads)
    next_links = link_pool.submit(fetch_links, chunks[0], token)
    t0 = time.time()
    n_ok = 0
    n_done = 0
    skipped = {}
    link_fails_in_a_row = 0
    bytes_per_photo = est_bytes_per_photo
    size_before = fc.dir_bytes(fc.full_dir) + fc.dir_bytes(fc.export_images_dir)
    photos_written = 0
    stopped = None

    for c, chunk in enumerate(chunks):
        ok, size_text = fc.size_status(extra_bytes=len(chunk) * bytes_per_photo)
        if not ok:
            stopped = "SIZE CAP REACHED"
            log(f"SIZE CAP REACHED (or /home low): {size_text}. Stopping downloads cleanly.")
            break
        links, failed_batches, auth_error = next_links.result()
        if c + 1 < len(chunks):
            next_links = link_pool.submit(fetch_links, chunks[c + 1], token)
        if auth_error:
            stopped = "auth"
            log("Mapillary rejected the token (401/403). Stopping.")
            break
        if failed_batches * link_batch >= len(chunk) * 0.5:
            link_fails_in_a_row += 1
            log(f"chunk {c}: {failed_batches} link batches failed")
            if link_fails_in_a_row >= max_link_fails:
                stopped = "API failing"
                log("Link requests keep failing. Stopping (not hammering the API).")
                break
            continue
        link_fails_in_a_row = 0

        tasks = []
        rows_out = []
        for r in chunk:
            info = links.get(r["image_id"])
            if info is None:
                rows_out.append(skip_row(r, "no link from API"))
                continue
            is_pano = bool(info.get("is_pano", r["is_pano"]))
            compass = info.get("compass_angle")
            if compass is None:
                compass = float(r["compass_angle"]) if r["compass_angle"] != "" else 0.0
            computed = info.get("computed_compass_angle")
            if computed is None and r["computed_compass_angle"] != "":
                computed = float(r["computed_compass_angle"])
            if not is_pano and dp.is_number(computed) and not dp.faces_road(float(computed), float(r["road_bearing"])):
                rows_out.append(skip_row(r, "does not face the road (computed compass)"))
                continue
            url = info.get("thumb_2048_url") or info.get("thumb_1024_url")
            if not url:
                rows_out.append(skip_row(r, "no thumb url"))
                continue
            task = dict(r)
            task.update({"url": url, "is_pano": is_pano, "compass": compass, "computed": computed})
            tasks.append(task)

        buffer = []
        feats_g = []
        feats_t = []
        feat_ids = []

        def flush():
            inputs = np.stack([b[1]["inputs"] for b in buffer])
            g, f, t = embedder.embed(inputs)
            checks = embedder.clip_quality(g, f)
            for (task, res), chk in zip(buffer, checks):
                keep_crop = int(task["rank"]) < args.keep_crops_rank
                if keep_crop:
                    with open(crop_dir / f"{task['image_id']}.jpg", "wb") as fh:
                        fh.write(res["jpeg"])
                row = {c2: "" for c2 in manifest_columns}
                for c2 in ["segment_id", "rank", "image_id", "captured_at", "road_bearing", "distance_m"]:
                    row[c2] = task[c2]
                row["is_pano"] = task["is_pano"]
                row["compass_angle"] = round(float(task["compass"]), 1)
                row["computed_compass_angle"] = "" if task["computed"] in (None, "") else round(float(task["computed"]), 1)
                row["heading_source"] = res["source"]
                row["crop_yaw"] = res["crop_yaw"]
                row["real_width"] = res["real_width"]
                for nm in quality.score_names:
                    row["q_" + nm] = res["scores"][nm]
                row["quality_ok"] = res["quality_ok"]
                row["quality_reason"] = res["quality_reason"]
                row["clip_score"], row["upside_score"], row["clip_reason"], row["clip_ok"] = chk
                row["crop_kept"] = keep_crop
                row["status"] = "ok"
                rows_out.append(row)
            feats_g.append(g.astype(np.float16))
            feats_t.append(t.astype(np.float16))
            feat_ids.extend([b[0]["image_id"] for b in buffer])
            buffer.clear()

        downloaded = download_pool.map(download, tasks)  # 8 downloads at a time, in order
        for task, res, reason, retry_later in pool.imap_unordered(work, downloaded, chunksize=2):
            n_done += 1
            if res is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                if not retry_later:
                    rows_out.append(skip_row(task, reason))
                continue
            n_ok += 1
            buffer.append((task, res))
            if len(buffer) >= gpu_batch:
                flush()
        if buffer:
            flush()
        if feat_ids:
            np.savez(feat_dir / f"part_{part_no:05d}.npz", image_id=np.array(feat_ids),
                     glob=np.concatenate(feats_g), tiles=np.concatenate(feats_t))
            part_no += 1
        append_rows(rows_out)  # after the feature file, so a crash never leaves rows without features
        photos_written += len(feat_ids)

        elapsed = time.time() - t0
        if c % 5 == 0 or c == len(chunks) - 1:
            size_now = fc.dir_bytes(fc.full_dir) + fc.dir_bytes(fc.export_images_dir)
            if photos_written > 0:
                bytes_per_photo = max(est_bytes_per_photo // 2, int((size_now - size_before) / photos_written * 1.2))
            log(f"chunk {c + 1}/{len(chunks)}: tried {n_done}, ok {n_ok}, skipped {sum(skipped.values())}, "
                f"{n_ok / elapsed:.1f} photos/s, {dp.api_calls} API calls, data {size_now / 1e9:.2f} GB")
    pool.close()
    pool.join()
    link_pool.shutdown(wait=True)
    download_pool.shutdown(wait=True)
    elapsed = time.time() - t0
    log(f"Done{'' if stopped is None else ' (stopped: ' + stopped + ')'}. {n_ok} photos processed in "
        f"{elapsed:.0f} s ({n_ok / max(elapsed, 1):.1f}/s). Skipped: {skipped}. API calls: {dp.api_calls}")
    ok, size_text = fc.size_status()
    log("Size: " + size_text)


if __name__ == "__main__":
    main()
