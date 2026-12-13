"""Fetch Mapillary photo METADATA for the sampled NYC and SF segments.

Run this BEFORE feasibility_nyc_sf.ipynb. It reads the samples and line geometry that the
notebook saved in data/nyc/ and data/sf/, and writes one cache file per segment to
data/mapillary_cache_nyc/ and data/mapillary_cache_sf/.

- Segments that already have a cache file are skipped, so it can be stopped and re-run.
- Segments that failed are written to failed.json in the cache folder and skipped on the next
  run, unless you pass --retry-failed.
- Each segment gets a time budget (segment_budget_s). Server errors (HTTP 5xx) are retried a
  few times, but after max_server_errors of them in one segment the segment is marked failed.
- Progress is written to the log every 25 segments.
- No images are downloaded, only metadata.
- The token is read from .env and only sent in the Authorization header. It is never printed.

Run detached:
  nohup setsid venv/bin/python pipeline/fetch_nyc_sf.py > /dev/null 2>&1 &
  (add --retry-failed to try the failed segments again)
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path
from datetime import datetime

import requests
import pandas as pd
from dotenv import load_dotenv

project_dir = str(Path(__file__).resolve().parent.parent)
log_path = os.path.join(project_dir, "pipeline", "logs", "fetch_nyc_sf.log")
os.makedirs(os.path.dirname(log_path), exist_ok=True)

mapillary_url = "https://graph.mapillary.com/images"
mapillary_fields = "id,captured_at,computed_geometry,geometry,compass_angle,computed_compass_angle,is_pano"
mapillary_limit = 2000
request_timeout = (10, 60)  # 10 s to connect, 60 s to read
log_every = 25
max_tries = 3            # tries per request (network errors, 429, 5xx)
max_server_errors = 6    # HTTP 5xx answers in one segment before we give up on it
segment_budget_s = 300   # time budget per segment (seconds)

meters_per_deg_lat = 111320.0
pad_m = 20
max_box_area = 0.009  # square degrees, a bit under Mapillary's 0.01 limit

api_calls = 0
api_errors = []
last_call_time = 0.0


def log(message):
    """Write one line to the log file (and to stdout)."""
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + message
    print(line, flush=True)
    with open(log_path, "a") as f:
        f.write(line + "\n")


def line_parts(geometry):
    """Return a list of lines, each a list of [lon, lat] points."""
    if geometry is None:
        return []
    if geometry["type"] == "LineString":
        return [geometry["coordinates"]]
    if geometry["type"] == "MultiLineString":
        return geometry["coordinates"]
    return []


def segment_bbox(parts):
    """[west, south, east, north] around the line, padded by pad_m meters."""
    lons = []
    lats = []
    for points in parts:
        for p in points:
            lons.append(p[0])
            lats.append(p[1])
    mid_lat = (min(lats) + max(lats)) / 2
    pad_lat = pad_m / meters_per_deg_lat
    pad_lon = pad_m / (meters_per_deg_lat * math.cos(math.radians(mid_lat)))
    return [min(lons) - pad_lon, min(lats) - pad_lat, max(lons) + pad_lon, max(lats) + pad_lat]


def split_bbox(bbox, n=None):
    """Cut a box into an n x n grid. If n is not given, pick n so every piece is under max_box_area."""
    west, south, east, north = bbox
    if n is None:
        area = (east - west) * (north - south)
        n = 1
        while area / (n * n) > max_box_area:
            n += 1
    step_lon = (east - west) / n
    step_lat = (north - south) / n
    boxes = []
    for i in range(n):
        for j in range(n):
            boxes.append([west + i * step_lon, south + j * step_lat,
                          west + (i + 1) * step_lon, south + (j + 1) * step_lat])
    return boxes


def mapillary_search(bbox, token, budget):
    """Return (list of images, error text). error text is None if it worked.
    budget is a dict with the segment's deadline and its count of server errors."""
    global api_calls, last_call_time
    params = {
        "fields": mapillary_fields,
        "bbox": ",".join(f"{v:.6f}" for v in bbox),  # west,south,east,north
        "limit": mapillary_limit,
    }
    auth = {"Authorization": "OAuth " + token}
    error = None
    for attempt in range(1, max_tries + 1):
        if time.time() > budget["deadline"]:
            return [], "time budget used up"
        if budget["server_errors"] >= max_server_errors:
            return [], "too many server errors"
        # at most 5 requests per second
        wait = 0.2 - (time.time() - last_call_time)
        if wait > 0:
            time.sleep(wait)
        last_call_time = time.time()
        api_calls += 1
        try:
            response = requests.get(mapillary_url, params=params, headers=auth,
                                    timeout=request_timeout)
        except requests.RequestException as err:
            error = "network error (" + type(err).__name__ + ")"  # no details, just the kind
            time.sleep(2 ** attempt)
            continue
        status = response.status_code
        if status == 200:
            try:
                return response.json().get("data", []), None
            except ValueError:
                error = "bad JSON"
                time.sleep(2 ** attempt)
                continue
        if status in (401, 403):
            return [], "auth"
        error = "HTTP " + str(status)
        if status >= 500:
            budget["server_errors"] += 1
        if status == 429 or status >= 500:
            time.sleep(2 ** attempt)  # 2, 4, 8 s
            continue
        break  # other errors (like 400) won't get better by retrying
    return [], error


def search_box(box, depth, token, budget):
    """Search one box. If it is full, split it in 4 and search those (up to depth 2).
    Returns (images, error, truncated)."""
    images, error = mapillary_search(box, token, budget)
    server_error = error is not None and error.startswith("HTTP 5")
    if error is not None and not (server_error and depth < 2):
        return [], error, False
    # A box that keeps giving 5xx is often just too busy (too many photos):
    # in that case we also cut it in 4 and try the smaller boxes.
    if error is None and len(images) < mapillary_limit:
        return images, None, False
    if error is None and depth >= 2:
        return images, None, True
    all_images = []
    truncated = False
    for small_box in split_bbox(box, 2):
        small_images, error, small_truncated = search_box(small_box, depth + 1, token, budget)
        if error is not None:
            return [], error, False
        all_images.extend(small_images)
        if small_truncated:
            truncated = True
    return all_images, None, truncated


def fetch_one(seg_id, parts, cache_file, token):
    """Fetch one segment and write its cache file. Returns None if OK, else the error text."""
    images_by_id = {}
    boxes = split_bbox(segment_bbox(parts))
    truncated = False
    budget = {"deadline": time.time() + segment_budget_s, "server_errors": 0}
    for box in boxes:
        images, error, box_truncated = search_box(box, 0, token, budget)
        if error is not None:
            return error
        if box_truncated:
            truncated = True
        for image in images:
            images_by_id[image["id"]] = image

    # write to a temp file first, then rename, so a crash never leaves half a file
    tmp_file = cache_file + ".tmp"
    with open(tmp_file, "w") as f:
        json.dump({"segment_id": seg_id, "boxes": boxes, "truncated": truncated,
                   "images": list(images_by_id.values())}, f)
    os.replace(tmp_file, cache_file)
    return None


def read_failed(cache_dir):
    """segment id -> error text, from failed.json in the cache folder (empty if there is none)."""
    path = os.path.join(cache_dir, "failed.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_failed(cache_dir, failed):
    with open(os.path.join(cache_dir, "failed.json"), "w") as f:
        json.dump(failed, f, indent=1)


def fetch_city(city, prefix, cache_dir, token, retry_failed):
    """Returns False if the token was rejected (so we should stop)."""
    sample = pd.read_csv(os.path.join(project_dir, "data", prefix, prefix + "_sample_segments.csv"),
                         dtype={"segment_id": str})
    with open(os.path.join(project_dir, "data", prefix, prefix + "_sample_lines.json")) as f:
        geoms = json.load(f)
    os.makedirs(cache_dir, exist_ok=True)
    old_failed = read_failed(cache_dir)
    failed = {}  # failed in this run (or skipped because they failed before)

    seg_ids = list(sample["segment_id"])
    total = len(seg_ids)
    cached = 0
    fetched = 0
    skipped_failed = 0
    no_line = 0
    log(f"{city}: starting, {total} sampled segments, {len(old_failed)} failed before "
        f"({'trying them again' if retry_failed else 'skipping them, use --retry-failed to try again'})")

    for n, seg_id in enumerate(seg_ids, start=1):
        cache_file = os.path.join(cache_dir, f"{seg_id}.json")
        if os.path.exists(cache_file):
            cached += 1
        elif seg_id in old_failed and not retry_failed:
            skipped_failed += 1
            failed[seg_id] = old_failed[seg_id]
        else:
            parts = line_parts(geoms.get(seg_id))
            if len(parts) == 0:
                no_line += 1
            else:
                error = fetch_one(seg_id, parts, cache_file, token)
                if error == "auth":
                    log(f"{city}: Mapillary rejected the token (401/403). Stopping.")
                    write_failed(cache_dir, failed)
                    return False
                if error is not None:
                    failed[seg_id] = error
                    api_errors.append((city, seg_id, error))
                    log(f"{city}: segment {seg_id} failed: {error}")
                    write_failed(cache_dir, failed)
                else:
                    fetched += 1
        if n % log_every == 0 or n == total:
            log(f"{city}: {n}/{total} done (already cached {cached}, fetched {fetched}, "
                f"failed {len(failed) - skipped_failed}, skipped as failed before {skipped_failed}, "
                f"no line {no_line}), API calls so far {api_calls}")

    write_failed(cache_dir, failed)
    log(f"{city}: finished. already cached {cached}, fetched now {fetched}, no line {no_line}, "
        f"failed {len(failed)} (listed in {os.path.join(cache_dir, 'failed.json')})")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-failed", action="store_true",
                        help="try the segments listed in failed.json again")
    args = parser.parse_args()

    load_dotenv(os.path.join(project_dir, ".env"))
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        log("MAPILLARY_TOKEN not found in .env. Stopping.")
        sys.exit(1)
    log("Mapillary token: found. Starting fetch (pid " + str(os.getpid()) + ")")

    ok = fetch_city("NYC", "nyc", os.path.join(project_dir, "data", "mapillary_cache_nyc"), token,
                    args.retry_failed)
    if ok:
        fetch_city("SF", "sf", os.path.join(project_dir, "data", "mapillary_cache_sf"), token,
                   args.retry_failed)

    log(f"ALL DONE. Mapillary API calls this run: {api_calls}, errors logged: {len(api_errors)}")
    for city, seg_id, error in api_errors:
        log(f"  error: {city} {seg_id} -> {error}")


if __name__ == "__main__":
    main()
