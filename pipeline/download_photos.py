"""Download and crop Mapillary photos for the road-surface model.

--trial : small trial run (about 50 photos per city x class, about 450 total) to check
          labels, crops and image size before the full download.
          Output: data/trial_photos/<city>/<class>/<image_id>_384.jpg and _768.jpg,
          data/trial_photos/manifest.csv and contact sheets in data/trial_photos/sheets/.
(no flag): full run. Same steps, every usable segment, up to 12 photos per segment (about 8 should
          survive the quality filter), output to data/photos/, size limit 3 GB, no raws kept.

Steps:
1. Pick photos per segment from the metadata already on disk (no API calls for this).
   The labeling rules are in pipeline/labels.py (shared with the feasibility notebooks):
   - NYC / SF: data/<city>/<city>_matched_images.csv, label_12m is the label (repaving-aware
     date match), photos taken on or after 2018-01-01.
   - Detroit: data/mapillary_cache_detroit/<segment_id>.json, only photos taken within 365 days
     of July 1 of the segment's evalyear. The label is the segment's class.
   - Photos within 10 m of a segment end are dropped (cross streets). A photo listed for several
     segments keeps the closest one (dropped if the labels disagree). Each segment has one class.
   - Photos are at least 10 m apart along the line.
   - Non-pano photos must face along the road (computed_compass_angle if known, else compass_angle,
     within 30 degrees of the road bearing, either direction). Panos are always kept, the crop
     picks the direction. The cached metadata may lack computed_compass_angle, so normal photos
     are checked again with the API's value before they are downloaded.
2. Ask the Mapillary API for fresh image links (in batches if the API allows it).
3. Download (thumb_2048 for all photos), crop, save two sizes.
   - Panos: a perspective view along the road (pitch and FOV are settings), then the bottom
     pano_bottom_trim of the view is cut off (car roof / camera mount) and the top pano_top_trim
     (sky). The width is cut to match, so the crop stays 4:3 and shows a narrower view.
   - Normal photos: drop the top flat_top_drop (sky) and the bottom flat_bottom_trim (hood,
     dashboard), then center-crop to 4:3.
   - Heading: computed_compass_angle from the API is used when there is one, else compass_angle.
4. Quality scores on the crop (pipeline/quality.py), then a row in manifest.csv with
   quality_ok and quality_reason. Contact sheets of kept / rejected photos per city.

Trial only: the downloaded originals are kept in data/trial_photos/raw/ so crop settings can be
changed without downloading again:
  --recrop          re-crop every selected photo from raw/ (no network), rewrite the manifest
  --compare-sheets  pano pitch and flat crop comparison sheets from raw/ (no network)
  --sky-sheets      pano top-trim and flat top-drop comparison sheets from raw/ (no network)
The full run never keeps raws.

It can be stopped and re-run: photos already in the manifest are skipped.
The token is read from .env and only sent in the Authorization header to graph.mapillary.com.
It is never printed or logged. Image links are not logged either, only image ids.

Run detached:
  nohup setsid <venv>/bin/python pipeline/download_photos.py --trial > /dev/null 2>&1 &
"""
import os
import sys
import csv
import json
import math
import time
import random
import argparse
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

import requests
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv

import quality
import labels  # shared labeling rules (also used by the feasibility notebooks)

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"
log_dir = project_dir / "pipeline" / "logs"

graph_url = "https://graph.mapillary.com/"
link_fields = "thumb_1024_url,thumb_2048_url,is_pano,compass_angle,computed_compass_angle"
request_timeout = (10, 60)  # 10 s to connect, 60 s to read
max_tries = 3
batch_size = 50  # ids per batch link request

seed = 42
min_gap_m = 10        # photos in one segment at least this far apart along the line
max_angle_diff = 30   # non-pano compass must be within this of the road bearing
trial_per_segment = 5   # photos per segment in the trial
full_per_segment = 12   # photos per segment in the full run (about 8 should survive the filter)
# Pano view: picked by eye on sheets/pano_pitch_compare.png. The road in a car-mounted pano is
# only the band from the horizon down to about -27 deg (below that is the car roof), so a
# narrower FOV and a strong bottom trim give the most road. With these values the cut line is
# at about -24 deg and the horizon at about 60% of the height.
pano_pitch = -10         # degrees, negative = look down
pano_fov = 70            # horizontal field of view in degrees
pano_bottom_trim = 0.35  # cut off this share of the (taller) pano view at the bottom (car roof)
# Top trim picked by eye on sheets/pano_sky_trim_compare.png: with 0.30 the horizon sits at about
# 20% from the top and the rest is road. The view gets narrower to stay 4:3 (real FOV about 41 deg,
# about 235 px of a 2048 px pano across), the bottom cut stays at about -24 deg.
pano_top_trim = 0.30     # cut off this share at the top (sky)
sky_trim_values = [0.25, 0.30, 0.35]  # pano top trims shown on sheets/pano_sky_trim_compare.png
flat_sky_values = [0.35, 0.42, 0.50]  # flat top drops shown on the same kind of sheet for flats
flat_top_drop = 0.35     # normal photos: drop this share at the top (sky). Checked again on
                         # sheets/flat_sky_trim_compare.png: higher values mostly zoom in and cut road
flat_bottom_trim = 0.20  # normal photos: drop this share at the bottom (hood, dashboard)
heading_warn_deg = 30    # log photos where computed and raw compass differ by more than this
big_size = (768, 576)
small_size = (384, 288)
jpeg_quality = 90
max_dir_mb = 3000        # full run (no raws kept)
trial_max_dir_mb = 800   # trial run, raws included
hand_check_per_group = 22  # photos per city x class in hand_check.csv (9 groups, about 200)

manifest_columns = (["city", "segment_id", "class", "rating", "rating_date", "image_id",
                     "captured_at", "is_pano", "compass_angle", "computed_compass_angle",
                     "heading_source", "road_bearing", "crop_heading", "crop_yaw", "crop_pitch",
                     "crop_fov", "crop_top", "crop_bottom", "distance_m", "path_768"]
                    + ["q_" + name for name in quality.score_names]
                    + ["quality_ok", "quality_reason", "clip_score"])
raw_info_columns = ["image_id", "is_pano", "compass_angle", "computed_compass_angle", "width", "height"]

api_calls = 0
cdn_calls = 0
last_call_time = 0.0
log_path = None


def log(message):
    """Write one line to the log file (and to stdout)."""
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + message
    print(line, flush=True)
    with open(log_path, "a") as f:
        f.write(line + "\n")


# ---------- step 1: candidate photos ----------
# All rules (dates, windows, cross-street photos, duplicates, one class per segment) are in
# pipeline/labels.py, so the notebooks' counts and this script always agree.

def angle_diff(a, b):
    """Smallest difference between two compass angles (0 to 180)."""
    return abs((a - b + 180) % 360 - 180)


def is_number(value):
    """True for a real number (not None, not empty, not NaN)."""
    if value is None or value == "":
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def log_rule_stats(city, stats):
    log(f"{city}: {stats['rows_with_label']} photo rows with a label; dropped: "
        f"before 2018 {stats.get('dropped_before_start', 0)}, near a segment end "
        f"{stats['dropped_near_segment_end']}, label conflict {stats['dropped_label_conflict']}, "
        f"minor class of a segment {stats['photos_dropped_minor_class']}; "
        f"{stats['photos_in_several_segments']} photos were in several segments (kept the closest); "
        f"usable {stats['usable_photos']}")


def to_candidates(photos, city, label_column):
    """Turn a usable-photos table into the candidate dicts used below."""
    candidates = []
    for r in photos.to_dict("records"):
        computed = r.get("computed_compass_angle")
        candidates.append({
            "city": city, "segment_id": str(r["segment_id"]), "class": r[label_column],
            "rating": r["rating"], "rating_date": r["rating_date"], "image_id": str(r["image_id"]),
            "captured_at": pd.Timestamp(r["captured_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            "is_pano": str(r["is_pano"]) == "True",
            "compass_angle": float(r["compass_angle"]) if is_number(r["compass_angle"]) else 0.0,
            "computed_compass_angle": float(computed) if is_number(computed) else "",
            "road_bearing": float(r["road_bearing"]), "along_m": float(r["along_m"]),
            "distance_m": float(r["distance_m"]),
        })
    return candidates


def load_nyc_sf(city):
    """Usable photos for NYC or SF (label_12m), from the notebook's matched table."""
    short = city.lower()
    matched = pd.read_csv(data_dir / short / f"{short}_matched_images.csv",
                          dtype={"segment_id": str, "image_id": str})
    matched["captured_at"] = pd.to_datetime(matched["captured_at"])
    matched = matched.rename(columns={"closest_rating": "rating"})
    photos, stats = labels.usable_photos(matched, "label_12m", start=labels.nyc_sf_start)
    log_rule_stats(city, stats)
    return to_candidates(photos, city, "label_12m")


def load_detroit():
    """Usable photos for the Detroit test sections (within 365 days of July 1 of evalyear)."""
    sample = pd.read_csv(data_dir / "detroit" / "test_sample.csv", dtype={"segment_id": str})
    with open(data_dir / "detroit" / "paser_detroit.geojson") as f:
        features = json.load(f)["features"]
    geoms = {}
    for feature in features:
        geoms[str(feature["properties"]["objectid"])] = feature["geometry"]
    table = labels.detroit_photo_table(sample, geoms, data_dir / "mapillary_cache_detroit")
    photos, stats = labels.usable_photos(table, "label")
    log_rule_stats("Detroit", stats)
    return to_candidates(photos, "Detroit", "label")


def selection_heading(photo):
    """Compass used for the road-direction rule: computed_compass_angle if there is one."""
    if is_number(photo.get("computed_compass_angle")):
        return float(photo["computed_compass_angle"])
    return float(photo["compass_angle"])


def faces_road(compass, road_bearing):
    """True if a non-pano photo looks along the road (either direction)."""
    diff = min(angle_diff(compass, road_bearing), angle_diff(compass, road_bearing + 180))
    return diff <= max_angle_diff


def pick_in_segment(photos, rng, max_per_segment):
    """Pick up to max_per_segment photos, at least min_gap_m apart along the line.
    Non-pano photos must face along the road (computed_compass_angle if known, else compass_angle)."""
    usable = []
    for p in photos:
        if p["is_pano"] or faces_road(selection_heading(p), p["road_bearing"]):
            usable.append(p)
    usable.sort(key=lambda p: p["image_id"])  # fixed order before shuffling, so the seed works
    rng.shuffle(usable)
    picked = []
    for p in usable:
        if len(picked) >= max_per_segment:
            break
        too_close = False
        for q in picked:
            if abs(p["along_m"] - q["along_m"]) < min_gap_m:
                too_close = True
                break
        if not too_close:
            picked.append(p)
    return picked


def select_photos(per_class, max_per_segment):
    """Pick photos for every city x class. per_class=None means no limit (full run)."""
    selected = []
    used_ids = set()
    for city in ["NYC", "SF", "Detroit"]:
        if city == "Detroit":
            candidates = load_detroit()
        else:
            candidates = load_nyc_sf(city)
        log(f"{city}: {len(candidates)} candidate photos")
        for cls in ["good", "medium", "bad"]:
            by_segment = {}
            for c in candidates:
                if c["class"] == cls:
                    by_segment.setdefault(c["segment_id"], []).append(c)
            rng = random.Random(seed)
            seg_ids = sorted(by_segment)
            rng.shuffle(seg_ids)
            chosen = []
            segments_used = 0
            for seg_id in seg_ids:
                if per_class is not None and len(chosen) >= per_class:
                    break
                picked = pick_in_segment(by_segment[seg_id], rng, max_per_segment)
                picked = [p for p in picked if p["image_id"] not in used_ids]
                if per_class is not None:
                    picked = picked[:per_class - len(chosen)]
                if picked:
                    segments_used += 1
                for p in picked:
                    used_ids.add(p["image_id"])
                    chosen.append(p)
            n_pano = sum(1 for p in chosen if p["is_pano"])
            log(f"  {city} {cls}: picked {len(chosen)} photos ({n_pano} panos) "
                f"from {segments_used} segments (of {len(seg_ids)} with photos)")
            selected.extend(chosen)
    return selected


# ---------- step 2 and 3: API and downloads ----------

def pace():
    """Wait so we never make more than 5 requests per second."""
    global last_call_time
    wait = 0.2 - (time.time() - last_call_time)
    if wait > 0:
        time.sleep(wait)
    last_call_time = time.time()


def get_with_retry(url, params=None, headers=None, is_api=True):
    """GET with up to max_tries tries. Returns (response, error text)."""
    global api_calls, cdn_calls
    error = None
    for attempt in range(1, max_tries + 1):
        pace()
        if is_api:
            api_calls += 1
        else:
            cdn_calls += 1
        try:
            response = requests.get(url, params=params, headers=headers, timeout=request_timeout)
        except requests.RequestException as err:
            error = "network error (" + type(err).__name__ + ")"  # no details, they can hold the URL
            time.sleep(2 ** attempt)
            continue
        status = response.status_code
        if status == 200:
            return response, None
        error = "HTTP " + str(status)
        if status == 429 or status >= 500:
            time.sleep(2 ** attempt)  # 2, 4, 8 s
            continue
        break  # other errors (like 400 or 404) won't get better by retrying
    return None, error


def get_links_batch(ids, token):
    """Ask for links for many ids in one request. Returns (dict id -> info, error text)."""
    auth = {"Authorization": "OAuth " + token}
    params = {"ids": ",".join(ids), "fields": link_fields}
    response, error = get_with_retry(graph_url, params=params, headers=auth)
    if error is not None:
        return {}, error
    try:
        data = response.json()
    except ValueError:
        return {}, "bad JSON"
    if not isinstance(data, dict):
        return {}, "unexpected reply"
    links = {}
    for image_id in ids:
        if isinstance(data.get(image_id), dict):
            links[image_id] = data[image_id]
    return links, None


def get_link_single(image_id, token):
    """Ask for the links of one image. Returns (info, error text)."""
    auth = {"Authorization": "OAuth " + token}
    response, error = get_with_retry(graph_url + image_id, params={"fields": link_fields}, headers=auth)
    if error is not None:
        return None, error
    try:
        return response.json(), None
    except ValueError:
        return None, "bad JSON"


def batch_works(test_ids, token):
    """Check if the ?ids= batch form works, using a few real ids."""
    links, error = get_links_batch(test_ids, token)
    if error is not None:
        log(f"Batch link test: failed ({error}), using one request per image")
        return False
    found = 0
    for image_id in test_ids:
        info = links.get(image_id)
        if info and (info.get("thumb_1024_url") or info.get("thumb_2048_url")):
            found += 1
    log(f"Batch link test: {found} of {len(test_ids)} ids came back with links")
    return found > 0


# ---------- cropping ----------

def flat_box(w, h, top_drop, bottom_trim):
    """Crop box for a normal photo: drop the sky at the top and the hood at the bottom,
    then center-crop the road band to 4:3."""
    top = int(round(h * top_drop))
    bottom = int(round(h * (1 - bottom_trim)))
    box_h = bottom - top
    if w / box_h > 4 / 3:
        new_w = int(round(box_h * 4 / 3))
        left = (w - new_w) // 2
        return (left, top, left + new_w, bottom)
    # too tall (portrait photo): keep the bottom part of the band
    new_h = int(round(w * 3 / 4))
    return (0, bottom - new_h, w, bottom)


def crop_normal(img, top_drop, bottom_trim):
    w, h = img.size
    return img.crop(flat_box(w, h, top_drop, bottom_trim))


def render_pano(img, yaw_deg, pitch_deg, fov_deg, out_w, out_h):
    """Render a flat perspective view from an equirectangular pano.
    yaw_deg is measured from the pano's center column, positive = to the right (clockwise).
    pitch_deg negative = looking down."""
    src = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = src.shape[0], src.shape[1]
    f = (out_w / 2) / math.tan(math.radians(fov_deg) / 2)

    # camera rays: x right, y down, z forward
    jj, ii = np.meshgrid(np.arange(out_w), np.arange(out_h))
    x = (jj - out_w / 2 + 0.5) / f
    y = (ii - out_h / 2 + 0.5) / f
    z = np.ones_like(x)

    # tilt down (rotate around the x axis)
    a = math.radians(-pitch_deg)
    y2 = y * math.cos(a) + z * math.sin(a)
    z2 = -y * math.sin(a) + z * math.cos(a)
    # turn right (rotate around the vertical axis)
    r = math.radians(yaw_deg)
    x3 = x * math.cos(r) + z2 * math.sin(r)
    z3 = -x * math.sin(r) + z2 * math.cos(r)

    lon = np.arctan2(x3, z3)                        # -pi..pi, 0 = pano center
    lat = np.arctan2(-y2, np.sqrt(x3 * x3 + z3 * z3))  # up is positive
    u = (lon / (2 * math.pi) + 0.5) * W - 0.5
    v = (0.5 - lat / math.pi) * H - 0.5

    # bilinear sampling (wrap left/right, clamp top/bottom)
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    du = (u - u0)[..., None]
    dv = (v - v0)[..., None]
    u1 = (u0 + 1) % W
    u0 = u0 % W
    v1 = np.clip(v0 + 1, 0, H - 1)
    v0 = np.clip(v0, 0, H - 1)
    out = (src[v0, u0] * (1 - du) * (1 - dv) + src[v0, u1] * du * (1 - dv)
           + src[v1, u0] * (1 - du) * dv + src[v1, u1] * du * dv)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def pano_view_fov(fov, top_trim, bottom_trim):
    """Horizontal FOV that is really in the pano crop.
    The 'tall view' is a fov-wide view whose height is out_h / (1 - bottom_trim). We cut
    top_trim off its top and bottom_trim off its bottom, then keep the middle part of the width
    so the result is 4:3 again. So the kept width shrinks by keep / (1 - bottom_trim)."""
    keep = 1 - top_trim - bottom_trim
    half = math.tan(math.radians(fov) / 2) * keep / (1 - bottom_trim)
    return 2 * math.degrees(math.atan(half))


def crop_pano(img, yaw, pitch, fov, top_trim, bottom_trim, out_w, out_h):
    """Cut the sky (top_trim) and the car roof (bottom_trim) off a tall pano view.
    With top_trim = 0 this is the old crop. The view is rendered right away at the narrower
    FOV (same focal length), so there is only one resampling step."""
    keep = 1 - top_trim - bottom_trim
    tall_h = int(round(out_h / keep))
    narrow_fov = pano_view_fov(fov, top_trim, bottom_trim)
    view = render_pano(img, yaw, pitch, narrow_fov, out_w, tall_h)
    top = int(round(tall_h * top_trim))
    return view.crop((0, top, out_w, top + out_h))


def pano_heading(road_bearing, compass):
    """Pick the road direction closest to where the pano center points."""
    back = (road_bearing + 180) % 360
    if angle_diff(road_bearing, compass) <= angle_diff(back, compass):
        return road_bearing
    return back


# ---------- one photo: crop, save, score ----------

def choose_compass(compass, computed):
    """Prefer the computed (corrected) compass angle. Returns (angle, source)."""
    if computed is not None and computed != "":
        return float(computed), "computed"
    return float(compass), "raw"


def process_photo(img, photo, is_pano, compass, computed, out_dir, crop):
    """Crop one photo, save the 768 and 384 px versions and score the crop.
    crop is a dict with pitch, fov, pano_top, pano_trim, flat_top, flat_bottom.
    Returns (manifest row, None) or (None, skip reason)."""
    image_id = photo["image_id"]
    heading_compass, source = choose_compass(compass, computed)
    road_bearing = float(photo["road_bearing"])
    crop_heading = ""
    crop_yaw = ""
    crop_pitch = ""
    crop_fov = ""
    score_size = None  # default 384 x 288
    if is_pano:
        w, h = img.size
        if abs(w / h - 2) > 0.05:
            return None, "pano not 2:1"
        heading = pano_heading(road_bearing, heading_compass)
        yaw = (heading - heading_compass + 180) % 360 - 180
        view = crop_pano(img, yaw, crop["pitch"], crop["fov"], crop["pano_top"], crop["pano_trim"],
                         big_size[0], big_size[1])
        crop_heading = round(heading, 1)
        crop_yaw = round(yaw, 1)
        crop_pitch = crop["pitch"]
        crop_fov = crop["fov"]
        crop_top = crop["pano_top"]
        crop_bottom = crop["pano_trim"]
        # score the pano crop at its real resolution (it is stretched up to 768 px)
        real_w = int(round(w * pano_view_fov(crop["fov"], crop["pano_top"], crop["pano_trim"]) / 360))
        if real_w < quality.work_size[0]:
            score_size = (real_w, int(round(real_w * 3 / 4)))
    else:
        view = crop_normal(img, crop["flat_top"], crop["flat_bottom"]).resize(big_size, Image.LANCZOS)
        crop_top = crop["flat_top"]
        crop_bottom = crop["flat_bottom"]

    folder = out_dir / photo["city"] / photo["class"]
    folder.mkdir(parents=True, exist_ok=True)
    path_768 = folder / f"{image_id}_768.jpg"
    view.save(path_768, quality=jpeg_quality)
    view.resize(small_size, Image.LANCZOS).save(folder / f"{image_id}_384.jpg", quality=jpeg_quality)

    scores = quality.score_image(view, score_size)
    ok, reason = quality.judge(scores)
    clip = quality.clip_score(view)  # None until CLIP is set up

    row = {
        "city": photo["city"], "segment_id": photo["segment_id"], "class": photo["class"],
        "rating": photo["rating"], "rating_date": photo["rating_date"], "image_id": image_id,
        "captured_at": photo["captured_at"], "is_pano": is_pano,
        "compass_angle": round(float(compass), 1),
        "computed_compass_angle": "" if computed in (None, "") else round(float(computed), 1),
        "heading_source": source, "road_bearing": road_bearing,
        "crop_heading": crop_heading, "crop_yaw": crop_yaw, "crop_pitch": crop_pitch,
        "crop_fov": crop_fov, "crop_top": crop_top, "crop_bottom": crop_bottom,
        "distance_m": photo["distance_m"],
        "path_768": str(path_768.relative_to(project_dir)),
        "quality_ok": ok, "quality_reason": reason, "clip_score": "" if clip is None else clip,
    }
    for name in quality.score_names:
        row["q_" + name] = scores[name]
    return row, None


# ---------- raws (trial only) ----------

def save_raw(raw_dir, image_id, content, info_row):
    """Keep the downloaded original bytes and the API info needed to crop it again."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_dir / f"{image_id}.jpg", "wb") as f:
        f.write(content)
    info_path = raw_dir / "raw_info.csv"
    new_file = not info_path.exists()
    with open(info_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=raw_info_columns)
        if new_file:
            writer.writeheader()
        writer.writerow(info_row)


def read_raw_info(raw_dir):
    """image_id -> raw info row (the last row wins if an id was saved twice)."""
    info = {}
    info_path = raw_dir / "raw_info.csv"
    if info_path.exists():
        with open(info_path) as f:
            for row in csv.DictReader(f):
                info[row["image_id"]] = row
    return info


def read_selection(selection_path):
    with open(selection_path) as f:
        return list(csv.DictReader(f))


def open_raw(raw_dir, image_id):
    with Image.open(raw_dir / f"{image_id}.jpg") as im:
        return im.convert("RGB")


def recrop(out_dir, manifest_path, selection_path, crop):
    """Crop every selected photo again from raw/ (no network) and rewrite the manifest."""
    raw_dir = out_dir / "raw"
    info = read_raw_info(raw_dir)
    selection = read_selection(selection_path)
    log(f"Re-crop from raws: {len(selection)} selected, {len(info)} raws, settings {crop}")
    if manifest_path.exists():
        manifest_path.unlink()
    saved = 0
    skipped = {}
    for photo in selection:
        r = info.get(photo["image_id"])
        if r is None or not (raw_dir / f"{photo['image_id']}.jpg").exists():
            reason = "no raw"
        else:
            img = open_raw(raw_dir, photo["image_id"])
            row, reason = process_photo(img, photo, r["is_pano"] == "True", r["compass_angle"],
                                        r["computed_compass_angle"], out_dir, crop)
            if row is not None:
                append_manifest(manifest_path, row)
                saved += 1
                continue
        skipped[reason] = skipped.get(reason, 0) + 1
        log(f"skip {photo['image_id']} ({photo['city']} {photo['class']}): {reason}")
    log(f"Re-crop done. Saved {saved}, skipped {sum(skipped.values())}: {skipped}")


# ---------- reports ----------

def compass_stats(manifest_path):
    """How often computed_compass_angle is there and how often it differs from compass_angle."""
    with open(manifest_path) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    flats_turned = 0
    for r in rows:
        key = r["city"] + (" pano" if r["is_pano"] == "True" else " flat")
        g = groups.setdefault(key, {"photos": 0, "computed": 0, "big_diff": 0})
        g["photos"] += 1
        if r["computed_compass_angle"] == "":
            continue
        g["computed"] += 1
        computed = float(r["computed_compass_angle"])
        if angle_diff(computed, float(r["compass_angle"])) > heading_warn_deg:
            g["big_diff"] += 1
        if r["is_pano"] != "True":
            bearing = float(r["road_bearing"])
            diff = min(angle_diff(computed, bearing), angle_diff(computed, bearing + 180))
            if diff > max_angle_diff:
                flats_turned += 1
    log(f"Compass check (computed vs raw compass_angle, differ = more than {heading_warn_deg} deg):")
    for key in sorted(groups):
        g = groups[key]
        log(f"  {key}: {g['photos']} photos, {g['computed']} with computed angle, {g['big_diff']} differ")
    log(f"  flats that would fail the {max_angle_diff} deg road-direction rule with the computed angle: "
        f"{flats_turned}")


def quality_stats(manifest_path):
    """Log rejection counts per city x class and per reason, plus score percentiles."""
    with open(manifest_path) as f:
        rows = list(csv.DictReader(f))
    log("Quality filter: rejected / total per city x class")
    for city in ["NYC", "SF", "Detroit"]:
        parts = []
        for cls in ["good", "medium", "bad"]:
            group = [r for r in rows if r["city"] == city and r["class"] == cls]
            bad = sum(1 for r in group if r["quality_ok"] != "True")
            parts.append(f"{cls} {bad}/{len(group)}")
        log(f"  {city}: " + ", ".join(parts))
    reasons = {}
    for r in rows:
        if r["quality_ok"] == "True":
            continue
        for reason in r["quality_reason"].split(";"):
            reasons[reason] = reasons.get(reason, 0) + 1
    log(f"  reasons (a photo can have several): {reasons}")
    log("Score percentiles (5 / 25 / 50 / 75 / 95):")
    for name in quality.score_names:
        values = np.array([float(r["q_" + name]) for r in rows])
        p = np.percentile(values, [5, 25, 50, 75, 95])
        log(f"  {name}: " + " / ".join(f"{v:.3g}" for v in p))


# ---------- manifest ----------

def read_manifest(path):
    done = set()
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add(row["image_id"])
    return done


def append_manifest(path, row):
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_columns)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def prune_manifest(out_dir, manifest_path, selected):
    """Remove manifest rows (and their files) for photos that are no longer selected."""
    if not manifest_path.exists():
        return
    wanted = {}
    for p in selected:
        wanted[p["image_id"]] = (p["city"], p["class"])
    with open(manifest_path) as f:
        rows = list(csv.DictReader(f))
    keep = []
    removed = 0
    for row in rows:
        if wanted.get(row["image_id"]) == (row["city"], row["class"]):
            keep.append(row)
            continue
        removed += 1
        for size in ["384", "768"]:
            path = out_dir / row["city"] / row["class"] / f"{row['image_id']}_{size}.jpg"
            if path.exists():
                path.unlink()
        raw_path = out_dir / "raw" / f"{row['image_id']}.jpg"
        if raw_path.exists():
            raw_path.unlink()
    if removed:
        with open(manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_columns)
            writer.writeheader()
            writer.writerows(keep)
        log(f"Removed {removed} photos that no longer pass the selection rules")


def dir_size_mb(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total / 1e6


# ---------- contact sheets ----------

def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_sheets(out_dir, manifest_path):
    """One contact sheet per city x class, plus the 384 vs 768 comparison."""
    sheet_dir = out_dir / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    rows = []
    with open(manifest_path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    font = get_font(12)
    tile_w, tile_h = small_size
    label_h = 16
    cols = 10

    for city in ["NYC", "SF", "Detroit"]:
        for cls in ["good", "medium", "bad"]:
            group = [r for r in rows if r["city"] == city and r["class"] == cls]
            if not group:
                continue
            n_rows = (len(group) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * tile_w, n_rows * (tile_h + label_h)), "white")
            draw = ImageDraw.Draw(sheet)
            for n, r in enumerate(group):
                x = (n % cols) * tile_w
                y = (n // cols) * (tile_h + label_h)
                path = out_dir / city / cls / f"{r['image_id']}_384.jpg"
                if path.exists():
                    with Image.open(path) as tile:
                        sheet.paste(tile, (x, y + label_h))
                kind = "pano" if r["is_pano"] == "True" else "flat"
                text = f"r={r['rating']}  {r['captured_at'][:4]}  {kind}  seg {r['segment_id'][-6:]}"
                color = "black"
                if r.get("quality_ok") == "False":
                    text = text + "  X " + r["quality_reason"]
                    color = "red"
                draw.text((x + 3, y + 1), text, fill=color, font=font)
            sheet.save(sheet_dir / f"{city}_{cls}.png")
            log(f"Sheet saved: sheets/{city}_{cls}.png ({len(group)} tiles)")

    # size comparison: 2 photos per city (one pano and one flat if possible)
    examples = []
    for city in ["NYC", "SF", "Detroit"]:
        city_rows = [r for r in rows if r["city"] == city]
        panos = [r for r in city_rows if r["is_pano"] == "True"]
        flats = [r for r in city_rows if r["is_pano"] != "True"]
        pick = []
        if panos:
            pick.append(panos[0])
        if flats:
            pick.append(flats[0])
        for r in city_rows:
            if len(pick) >= 2:
                break
            if r not in pick:
                pick.append(r)
        examples.extend(pick)

    # pavement patch: middle of the image, 1/4 of the width (lower down is often the car hood/roof)
    big_box = (288, 228, 480, 372)    # in 768x576 coords (192 x 144)
    small_box = (144, 114, 240, 186)  # same patch in 384x288 coords (96 x 72)
    panel_w, panel_h = small_size
    compare = Image.new("RGB", (3 * panel_w, len(examples) * (panel_h + label_h)), "white")
    draw = ImageDraw.Draw(compare)
    for n, r in enumerate(examples):
        y = n * (panel_h + label_h)
        folder = out_dir / r["city"] / r["class"]
        with Image.open(folder / f"{r['image_id']}_384.jpg") as im_small, \
                Image.open(folder / f"{r['image_id']}_768.jpg") as im_big:
            full = im_small.copy()
            ImageDraw.Draw(full).rectangle(small_box, outline="red", width=2)
            # NEAREST so the real pixels show
            patch_small = im_small.crop(small_box).resize((panel_w, panel_h), Image.NEAREST)
            patch_big = im_big.crop(big_box).resize((panel_w, panel_h), Image.NEAREST)
        compare.paste(full, (0, y + label_h))
        compare.paste(patch_small, (panel_w, y + label_h))
        compare.paste(patch_big, (2 * panel_w, y + label_h))
        kind = "pano" if r["is_pano"] == "True" else "flat"
        draw.text((3, y + 1), f"{r['city']} {r['class']} {kind} {r['image_id']}", fill="black", font=font)
        draw.text((panel_w + 3, y + 1), "384 px version (patch, zoomed 4x)", fill="black", font=font)
        draw.text((2 * panel_w + 3, y + 1), "768 px version (patch, zoomed 2x)", fill="black", font=font)
    compare.save(sheet_dir / "size_compare.png")
    log(f"Sheet saved: sheets/size_compare.png ({len(examples)} examples)")

    make_quality_sheets(out_dir, rows)


def tile_sheet(rows, out_dir, sheet_path, tile_size, cols, title):
    """Draw a grid of 384 px photos (scaled to tile_size) with the quality reason on each tile."""
    font = get_font(11)
    tile_w, tile_h = tile_size
    label_h = 28
    title_h = 20
    n_rows = max(1, (len(rows) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * tile_w, title_h + n_rows * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 3), title, fill="black", font=get_font(14))
    for n, r in enumerate(rows):
        x = (n % cols) * tile_w
        y = title_h + (n // cols) * (tile_h + label_h)
        path = out_dir / r["city"] / r["class"] / f"{r['image_id']}_384.jpg"
        if path.exists():
            with Image.open(path) as tile:
                sheet.paste(tile.resize(tile_size, Image.LANCZOS), (x, y + label_h))
        kind = "pano" if r["is_pano"] == "True" else "flat"
        color = "black" if r["quality_ok"] == "True" else "red"
        draw.text((x + 3, y + 1), f"{r['class']} {kind} {r['image_id']}", fill="black", font=font)
        draw.text((x + 3, y + 14), r["quality_reason"], fill=color, font=font)
    sheet.save(sheet_path)
    log(f"Sheet saved: sheets/{sheet_path.name} ({len(rows)} tiles)")


def make_quality_sheets(out_dir, rows):
    """Kept and rejected photos per city, with the reason on each tile."""
    sheet_dir = out_dir / "sheets"
    for city in ["NYC", "SF", "Detroit"]:
        city_rows = [r for r in rows if r["city"] == city]
        rejected = [r for r in city_rows if r["quality_ok"] != "True"]
        kept = [r for r in city_rows if r["quality_ok"] == "True"]
        tile_sheet(rejected, out_dir, sheet_dir / f"quality_rejected_{city}.png", (256, 192), 12,
                   f"{city}: rejected by the quality filter ({len(rejected)} of {len(city_rows)})")
        tile_sheet(kept, out_dir, sheet_dir / f"quality_kept_{city}.png", (256, 192), 12,
                   f"{city}: kept by the quality filter ({len(kept)} of {len(city_rows)})")


def write_hand_check(out_dir, rows):
    """A stratified sample (per city x class, rejected photos over-sampled) to mark by hand.
    It is not overwritten once someone has started filling in usable_by_eye."""
    path = out_dir / "hand_check.csv"
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get("usable_by_eye", "").strip():
                    log("hand_check.csv already has marks, not overwriting it")
                    return
    picked = []
    for city in ["NYC", "SF", "Detroit"]:
        for cls in ["good", "medium", "bad"]:
            group = [r for r in rows if r["city"] == city and r["class"] == cls]
            group.sort(key=lambda r: r["image_id"])
            rng = random.Random(seed)
            rng.shuffle(group)
            rejected = [r for r in group if r["quality_ok"] != "True"]
            kept = [r for r in group if r["quality_ok"] == "True"]
            # up to a third rejected photos, so the filter's mistakes can be checked both ways
            take = rejected[:hand_check_per_group // 3]
            take = take + kept[:hand_check_per_group - len(take)]
            picked.extend(take)
    columns = ["image_id", "city", "class", "path_768", "is_pano", "quality_ok", "quality_reason",
               "usable_by_eye"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in picked:
            out = {}
            for c in columns:
                out[c] = r.get(c, "")
            out["usable_by_eye"] = ""
            writer.writerow(out)
    log(f"hand_check.csv written: {len(picked)} photos")


def make_compare_sheets(out_dir, selection_path, crop):
    """Pano pitch and flat crop comparison sheets, made from raw/ (no network)."""
    raw_dir = out_dir / "raw"
    info = read_raw_info(raw_dir)
    sheet_dir = out_dir / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    selection = read_selection(selection_path)
    font = get_font(12)
    label_h = 16

    # --- panos: 12 Detroit, 3 NYC, 3 SF, spread over the classes ---
    examples = []
    for city, count in [("Detroit", 12), ("NYC", 3), ("SF", 3)]:
        panos = [p for p in selection if p["city"] == city and info.get(p["image_id"], {}).get("is_pano") == "True"]
        step = max(1, len(panos) // count)
        examples.extend(panos[::step][:count])
    pitches = [-5, -10, -15]
    if crop["pitch"] not in pitches:
        pitches.append(crop["pitch"])  # the current setting, for reference
    trim = crop["pano_trim"]
    tile_w = 320
    tile_h = int(round(240 / (1 - trim)))  # full view before the trim, a red line marks the cut
    cut_y = 240
    cols = 1 + len(pitches)
    sheet = Image.new("RGB", (cols * tile_w, label_h + len(examples) * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((3, 1), f"Pano views, FOV {crop['fov']}. Below the red line is cut off (trim {trim}). "
                      f"Column 1 = old crop (pitch -20, no trim).", fill="black", font=font)
    for n, p in enumerate(examples):
        r = info[p["image_id"]]
        img = open_raw(raw_dir, p["image_id"])
        compass, _ = choose_compass(r["compass_angle"], r["computed_compass_angle"])
        heading = pano_heading(float(p["road_bearing"]), compass)
        yaw = (heading - compass + 180) % 360 - 180
        y = label_h + n * (tile_h + label_h)
        old = render_pano(img, yaw, -20, crop["fov"], tile_w, 240)
        sheet.paste(old, (0, y + label_h))
        draw.text((3, y + 1), f"{p['city']} {p['class']} {p['image_id']}  old", fill="black", font=font)
        for k, pitch in enumerate(pitches):
            view = render_pano(img, yaw, pitch, crop["fov"], tile_w, tile_h)
            x = (k + 1) * tile_w
            sheet.paste(view, (x, y + label_h))
            draw.line((x, y + label_h + cut_y, x + tile_w - 1, y + label_h + cut_y), fill="red", width=2)
            draw.text((x + 3, y + 1), f"pitch {pitch}", fill="black", font=font)
    sheet.save(sheet_dir / "pano_pitch_compare.png")
    log(f"Sheet saved: sheets/pano_pitch_compare.png ({len(examples)} panos)")

    # --- flats: 9 NYC, 9 SF ---
    examples = []
    for city in ["NYC", "SF"]:
        flats = [p for p in selection if p["city"] == city and info.get(p["image_id"], {}).get("is_pano") == "False"]
        step = max(1, len(flats) // 9)
        examples.extend(flats[::step][:9])
    panel_w, panel_h = 320, 240
    sheet = Image.new("RGB", (3 * panel_w, label_h + len(examples) * (panel_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((3, 1), f"Flat photos. Left: original, yellow = old crop (bottom 60%), red = new crop "
                      f"(top {crop['flat_top']}, bottom {crop['flat_bottom']}). Middle: old. Right: new.",
              fill="black", font=font)
    for n, p in enumerate(examples):
        img = open_raw(raw_dir, p["image_id"])
        w, h = img.size
        y = label_h + n * (panel_h + label_h)
        scale = min(panel_w / w, panel_h / h)
        full = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        d = ImageDraw.Draw(full)
        old_box = flat_box(w, h, 0.4, 0.0)
        new_box = flat_box(w, h, crop["flat_top"], crop["flat_bottom"])
        d.rectangle([int(v * scale) for v in old_box], outline="yellow", width=2)
        d.rectangle([int(v * scale) for v in new_box], outline="red", width=2)
        sheet.paste(full, (0, y + label_h))
        sheet.paste(img.crop(old_box).resize((panel_w, panel_h), Image.LANCZOS), (panel_w, y + label_h))
        sheet.paste(img.crop(new_box).resize((panel_w, panel_h), Image.LANCZOS), (2 * panel_w, y + label_h))
        draw.text((3, y + 1), f"{p['city']} {p['class']} {p['image_id']}  {w}x{h}", fill="black", font=font)
    sheet.save(sheet_dir / "flat_crop_compare.png")
    log(f"Sheet saved: sheets/flat_crop_compare.png ({len(examples)} photos)")


def pano_horizon_row(pitch, fov, top_trim, bottom_trim, out_w, out_h):
    """Row of the horizon in the final pano crop (can be negative = above the crop)."""
    keep = 1 - top_trim - bottom_trim
    tall_h = int(round(out_h / keep))
    narrow_fov = pano_view_fov(fov, top_trim, bottom_trim)
    f = (out_w / 2) / math.tan(math.radians(narrow_fov) / 2)
    horizon = tall_h / 2 + f * math.tan(math.radians(pitch))  # pitch < 0 puts it above the middle
    return horizon - int(round(tall_h * top_trim))


def make_sky_trim_sheets(out_dir, selection_path, crop):
    """Pano top-trim comparison (sheets/pano_sky_trim_compare.png) and the same for the flat
    top drop (sheets/flat_sky_trim_compare.png). Made from raw/ (no network).
    A cyan line marks the horizon in the pano crops."""
    raw_dir = out_dir / "raw"
    info = read_raw_info(raw_dir)
    sheet_dir = out_dir / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    selection = read_selection(selection_path)
    font = get_font(12)
    label_h = 16
    tile_w, tile_h = 320, 240

    # --- panos: 8 Detroit, 4 NYC, 4 SF ---
    examples = []
    for city, count in [("Detroit", 8), ("NYC", 4), ("SF", 4)]:
        panos = [p for p in selection if p["city"] == city and info.get(p["image_id"], {}).get("is_pano") == "True"]
        step = max(1, len(panos) // count)
        examples.extend(panos[::step][:count])
    tops = [0.0] + sky_trim_values
    sheet = Image.new("RGB", (len(tops) * tile_w, label_h + len(examples) * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((3, 1), f"Pano top trim (pitch {crop['pitch']}, FOV setting {crop['fov']}, bottom trim "
                      f"{crop['pano_trim']}). Cyan = horizon. Column 1 = current crop (no top trim).",
              fill="black", font=font)
    for n, p in enumerate(examples):
        r = info[p["image_id"]]
        img = open_raw(raw_dir, p["image_id"])
        compass, _ = choose_compass(r["compass_angle"], r["computed_compass_angle"])
        heading = pano_heading(float(p["road_bearing"]), compass)
        yaw = (heading - compass + 180) % 360 - 180
        y = label_h + n * (tile_h + label_h)
        for k, top in enumerate(tops):
            view = crop_pano(img, yaw, crop["pitch"], crop["fov"], top, crop["pano_trim"], tile_w, tile_h)
            x = k * tile_w
            sheet.paste(view, (x, y + label_h))
            hy = pano_horizon_row(crop["pitch"], crop["fov"], top, crop["pano_trim"], tile_w, tile_h)
            if 0 <= hy < tile_h:
                draw.line((x, y + label_h + hy, x + tile_w - 1, y + label_h + hy), fill="cyan", width=1)
            real_w = int(round(int(r["width"]) * pano_view_fov(crop["fov"], top, crop["pano_trim"]) / 360))
            text = f"top {top}: FOV {pano_view_fov(crop['fov'], top, crop['pano_trim']):.0f}, {real_w} px"
            if k == 0:
                text = f"{p['city']} {p['class']} {p['image_id'][-6:]}  " + text
            draw.text((x + 3, y + 1), text, fill="black", font=font)
    sheet.save(sheet_dir / "pano_sky_trim_compare.png")
    log(f"Sheet saved: sheets/pano_sky_trim_compare.png ({len(examples)} panos)")

    # --- flats: 8 NYC, 8 SF ---
    examples = []
    for city in ["NYC", "SF"]:
        flats = [p for p in selection if p["city"] == city and info.get(p["image_id"], {}).get("is_pano") == "False"]
        step = max(1, len(flats) // 8)
        examples.extend(flats[::step][:8])
    cols = 1 + len(flat_sky_values)
    sheet = Image.new("RGB", (cols * tile_w, label_h + len(examples) * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((3, 1), f"Flat top drop (bottom trim {crop['flat_bottom']}). Column 1 = original, "
                      f"then the crop for each top drop.", fill="black", font=font)
    for n, p in enumerate(examples):
        img = open_raw(raw_dir, p["image_id"])
        w, h = img.size
        y = label_h + n * (tile_h + label_h)
        scale = min(tile_w / w, tile_h / h)
        sheet.paste(img.resize((int(w * scale), int(h * scale)), Image.LANCZOS), (0, y + label_h))
        draw.text((3, y + 1), f"{p['city']} {p['class']} {p['image_id'][-6:]} {w}x{h}", fill="black", font=font)
        for k, top in enumerate(flat_sky_values):
            box = flat_box(w, h, top, crop["flat_bottom"])
            x = (k + 1) * tile_w
            sheet.paste(img.crop(box).resize((tile_w, tile_h), Image.LANCZOS), (x, y + label_h))
            draw.text((x + 3, y + 1), f"top {top}: {box[2] - box[0]} px wide", fill="black", font=font)
    sheet.save(sheet_dir / "flat_sky_trim_compare.png")
    log(f"Sheet saved: sheets/flat_sky_trim_compare.png ({len(examples)} photos)")


# ---------- main ----------

def finish(out_dir, manifest_path, trial):
    """Stats, contact sheets and (trial only) the hand check list."""
    compass_stats(manifest_path)
    quality_stats(manifest_path)
    make_sheets(out_dir, manifest_path)
    if trial:
        with open(manifest_path) as f:
            rows = list(csv.DictReader(f))
        write_hand_check(out_dir, rows)
    log(f"Total size of {out_dir.name}: {dir_size_mb(out_dir):.1f} MB")


def main():
    global log_path
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true", help="small trial run (about 450 photos)")
    parser.add_argument("--sheets-only", action="store_true", help="only redraw the contact sheets")
    parser.add_argument("--recrop", action="store_true", help="trial only: crop again from raw/, no network")
    parser.add_argument("--sky-sheets", action="store_true",
                        help="trial only: pano top-trim and flat top-drop comparison sheets from raw/")
    parser.add_argument("--compare-sheets", action="store_true",
                        help="trial only: pano pitch and flat crop comparison sheets from raw/")
    parser.add_argument("--pitch", type=float, default=pano_pitch)
    parser.add_argument("--fov", type=float, default=pano_fov)
    parser.add_argument("--pano-top", type=float, default=pano_top_trim)
    parser.add_argument("--pano-trim", type=float, default=pano_bottom_trim)
    parser.add_argument("--flat-top", type=float, default=flat_top_drop)
    parser.add_argument("--flat-bottom", type=float, default=flat_bottom_trim)
    args = parser.parse_args()
    crop = {"pitch": args.pitch, "fov": args.fov, "pano_top": args.pano_top, "pano_trim": args.pano_trim,
            "flat_top": args.flat_top, "flat_bottom": args.flat_bottom}

    if args.trial:
        out_dir = data_dir / "trial_photos"
        log_path = log_dir / "download_trial.log"
        per_class = 50
        max_per_segment = trial_per_segment
        size_limit = trial_max_dir_mb
    else:
        out_dir = data_dir / "photos"
        log_path = log_dir / "download_full.log"
        per_class = None
        max_per_segment = full_per_segment
        size_limit = max_dir_mb
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    selection_path = out_dir / "selection.csv"
    raw_dir = out_dir / "raw"

    if args.sheets_only:
        make_sheets(out_dir, manifest_path)
        return
    if args.recrop or args.compare_sheets or args.sky_sheets:
        if not args.trial:
            log("--recrop, --compare-sheets and --sky-sheets only work with --trial (raws are only kept there)")
            sys.exit(1)
        if args.compare_sheets:
            make_compare_sheets(out_dir, selection_path, crop)
        if args.sky_sheets:
            make_sky_trim_sheets(out_dir, selection_path, crop)
        if args.recrop:
            recrop(out_dir, manifest_path, selection_path, crop)
            finish(out_dir, manifest_path, args.trial)
        return

    load_dotenv(project_dir / ".env")
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        log("MAPILLARY_TOKEN not found in .env. Stopping.")
        sys.exit(1)
    log("Mapillary token: found. Starting (pid " + str(os.getpid()) + ", trial=" + str(args.trial) + ")")
    log(f"Crop settings: {crop}")

    # step 1: selection. It is always redone (same seed, same result) so rule changes take effect.
    selected = select_photos(per_class, max_per_segment)
    pd.DataFrame(selected).to_csv(selection_path, index=False)
    log(f"Selection saved: {len(selected)} photos")
    # a manifest from an older version of this script (other columns) is set aside, not mixed in
    if manifest_path.exists():
        with open(manifest_path) as f:
            header = f.readline().strip().split(",")
        if header != manifest_columns:
            manifest_path.rename(out_dir / "manifest_old_format.csv")
            log("Manifest has old columns: renamed to manifest_old_format.csv, starting a new one")
    prune_manifest(out_dir, manifest_path, selected)

    done = read_manifest(manifest_path)
    todo = [p for p in selected if p["image_id"] not in done]
    log(f"Already done: {len(selected) - len(todo)}, to do: {len(todo)}")
    if not todo:
        finish(out_dir, manifest_path, args.trial)
        return

    # step 2: test the batch form once
    use_batch = batch_works([p["image_id"] for p in todo[:3]], token)

    saved = 0
    skipped = {}
    used_1024 = 0

    def skip(photo, reason):
        skipped[reason] = skipped.get(reason, 0) + 1
        log(f"skip {photo['image_id']} ({photo['city']} {photo['class']}): {reason}")

    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        ids = [p["image_id"] for p in chunk]
        links = {}
        if use_batch:
            links, error = get_links_batch(ids, token)
            if error is not None:
                log(f"Batch link request failed ({error}), trying one by one")
        for image_id in ids:
            if image_id not in links:
                info, error = get_link_single(image_id, token)
                if info is not None:
                    links[image_id] = info

        for photo in chunk:
            image_id = photo["image_id"]
            info = links.get(image_id)
            if info is None:
                skip(photo, "no link from API")
                continue
            is_pano = bool(info.get("is_pano", photo["is_pano"]))
            compass = info.get("compass_angle")
            if compass is None:
                compass = float(photo["compass_angle"])
            computed = info.get("computed_compass_angle")
            # the cached metadata may not have computed_compass_angle, the API answer does:
            # check the road direction again before downloading a normal photo
            if not is_pano and is_number(computed) and not faces_road(float(computed), float(photo["road_bearing"])):
                skip(photo, "does not face the road (computed compass)")
                continue
            url = info.get("thumb_2048_url")
            if not url:
                url = info.get("thumb_1024_url")
                used_1024 += 1
            if not url:
                skip(photo, "no thumb url")
                continue

            # step 3: download (no auth header: this is the CDN, not the API)
            response, error = get_with_retry(url, is_api=False)
            if error is not None:
                skip(photo, "download " + error)
                continue
            try:
                img = Image.open(BytesIO(response.content)).convert("RGB")
            except Exception:
                skip(photo, "bad image data")
                continue

            if args.trial:  # raws are only kept in the trial; the full run keeps just the crops
                save_raw(raw_dir, image_id, response.content, {
                    "image_id": image_id, "is_pano": is_pano, "compass_angle": compass,
                    "computed_compass_angle": "" if computed is None else computed,
                    "width": img.size[0], "height": img.size[1],
                })

            row, reason = process_photo(img, photo, is_pano, compass, computed, out_dir, crop)
            if row is None:
                skip(photo, reason)
                continue

            # step 4: manifest
            append_manifest(manifest_path, row)
            saved += 1

        size = dir_size_mb(out_dir)
        log(f"Progress: {start + len(chunk)}/{len(todo)} tried, {saved} saved, "
            f"{api_calls} API calls, {cdn_calls} downloads, {size:.1f} MB")
        if size > size_limit:
            log(f"Folder is over {size_limit} MB. Stopping.")
            sys.exit(1)

    log(f"Done. Saved {saved}, skipped {sum(skipped.values())}: {skipped}")
    log(f"API calls: {api_calls}, image downloads: {cdn_calls}, batch links: {use_batch}, "
        f"thumb_1024 fallbacks: {used_1024}")
    finish(out_dir, manifest_path, args.trial)


if __name__ == "__main__":
    main()
