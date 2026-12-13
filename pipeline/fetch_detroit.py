"""Fetch Mapillary photo METADATA for the sampled Detroit sections.

Run this AFTER the first part of feasibility_detroit.ipynb (sections 1-4), which saves
data/detroit/paser_detroit.geojson, test_sample.csv and coverage_sample.csv.
It writes one small cache file per section to data/mapillary_cache_detroit/<section_id>.json.

- Only photos taken since 2021-01-01 are asked for (start_captured_at), to keep things small.
- Only photos within 15 m of the section line are kept, with only the 6 fields we asked for.
- Sections that already have a cache file are skipped, so it can be stopped and re-run.
- Sections that failed are written to failed.json in the cache folder and skipped on the next
  run, unless you pass --retry-failed.
- Each section gets a time budget (segment_budget_s). Server errors (HTTP 5xx) are retried a
  few times, but after max_server_errors of them in one section the section is marked failed.
- Progress is written to the log every 25 sections.
- No images are downloaded, only metadata.
- The token is read from .env and only sent in the Authorization header. It is never printed.

Run detached:
  nohup setsid venv/bin/python pipeline/fetch_detroit.py > /dev/null 2>&1 &
  (add --retry-failed to try the failed sections again)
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
data_dir = os.path.join(project_dir, "data", "detroit")
cache_dir = os.path.join(project_dir, "data", "mapillary_cache_detroit")
log_path = os.path.join(project_dir, "pipeline", "logs", "fetch_detroit.log")
os.makedirs(os.path.dirname(log_path), exist_ok=True)

mapillary_url = "https://graph.mapillary.com/images"
mapillary_fields = "id,captured_at,computed_geometry,geometry,compass_angle,computed_compass_angle,is_pano"
keep_fields = ["id", "captured_at", "computed_geometry", "geometry", "compass_angle",
               "computed_compass_angle", "is_pano"]
mapillary_limit = 2000
start_captured_at = "2021-01-01T00:00:00Z"
request_timeout = (10, 60)  # 10 s to connect, 60 s to read
log_every = 25
max_tries = 3            # tries per request (network errors, 429, 5xx)
max_server_errors = 6    # HTTP 5xx answers in one section before we give up on it
segment_budget_s = 300   # time budget per section (seconds)

meters_per_deg_lat = 111320.0
pad_m = 20
max_box_area = 0.009  # square degrees, a bit under Mapillary's 0.01 limit
max_dist_m = 15

api_calls = 0
full_requests = 0  # requests that came back with exactly 2000 photos
api_errors = []
last_call_time = 0.0


def log(message):
    """Write one line to the log file (and to stdout)."""
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + message
    print(line, flush=True)
    with open(log_path, "a") as f:
        f.write(line + "\n")


# ---------- geometry helpers (same as in the notebook) ----------

def line_parts(geometry):
    """Return a list of lines, each a list of [lon, lat] points."""
    if geometry is None:
        return []
    if geometry["type"] == "LineString":
        return [geometry["coordinates"]]
    if geometry["type"] == "MultiLineString":
        return geometry["coordinates"]
    return []


def to_meters(lon, lat, lon0, lat0):
    """Flatten (lon, lat) to (x, y) in meters around the reference point (lon0, lat0)."""
    x = (lon - lon0) * meters_per_deg_lat * math.cos(math.radians(lat0))
    y = (lat - lat0) * meters_per_deg_lat
    return x, y


def point_to_piece_m(px, py, ax, ay, bx, by):
    """Distance from point P to the straight piece A-B (all in meters)."""
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        t = 0.0
    else:
        t = ((px - ax) * dx + (py - ay) * dy) / length_sq
        t = max(0.0, min(1.0, t))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.sqrt((px - cx) ** 2 + (py - cy) ** 2)


def point_to_line_m(lon, lat, parts):
    """Shortest distance in meters from a point to a (multi)line."""
    lon0, lat0 = parts[0][0][0], parts[0][0][1]
    px, py = to_meters(lon, lat, lon0, lat0)
    best = None
    for points in parts:
        for k in range(len(points)):
            ax, ay = to_meters(points[k][0], points[k][1], lon0, lat0)
            if k + 1 < len(points):
                bx, by = to_meters(points[k + 1][0], points[k + 1][1], lon0, lat0)
            else:
                bx, by = ax, ay
            d = point_to_piece_m(px, py, ax, ay, bx, by)
            if best is None or d < best:
                best = d
    return best


def photo_lon_lat(image):
    """Use the computed (corrected) position if there is one, else the raw GPS one."""
    geom = image.get("computed_geometry") or image.get("geometry")
    if geom is None:
        return None
    return geom["coordinates"][0], geom["coordinates"][1]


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
    """Cut a box into an n x n grid. If n is not given, pick n so every piece is at most max_box_area."""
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


# ---------- Mapillary ----------

def mapillary_search(bbox, token, budget):
    """Return (list of images, error text). error text is None if it worked.
    budget is a dict with the section's deadline and its count of server errors."""
    global api_calls, last_call_time
    params = {
        "fields": mapillary_fields,
        "bbox": ",".join(f"{v:.6f}" for v in bbox),  # west,south,east,north
        "start_captured_at": start_captured_at,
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


def search_box(box, depth, token, counts, budget):
    """Search one box. If it comes back full (2000), flag it, split it in 4 and search those
    (up to depth 2). Returns (images, error, truncated)."""
    global full_requests
    images, error = mapillary_search(box, token, budget)
    counts["requests"] += 1
    if error is not None:
        return [], error, False
    if len(images) < mapillary_limit:
        return images, None, False
    full_requests += 1
    counts["full_requests"] += 1
    if depth >= 2:
        return images, None, True
    all_images = []
    truncated = False
    for small_box in split_bbox(box, 2):
        small_images, error, small_truncated = search_box(small_box, depth + 1, token, counts, budget)
        if error is not None:
            return [], error, False
        all_images.extend(small_images)
        if small_truncated:
            truncated = True
    return all_images, None, truncated


def fetch_one(seg_id, parts, cache_file, token):
    """Fetch one section and write its cache file. Returns None if OK, else the error text."""
    images_by_id = {}
    boxes = split_bbox(segment_bbox(parts))
    truncated = False
    counts = {"requests": 0, "full_requests": 0}
    budget = {"deadline": time.time() + segment_budget_s, "server_errors": 0}
    for box in boxes:
        images, error, box_truncated = search_box(box, 0, token, counts, budget)
        if error is not None:
            return error
        if box_truncated:
            truncated = True
        for image in images:
            images_by_id[image["id"]] = image

    # keep only photos within 15 m of the line, and only the fields we asked for
    kept = []
    for image in images_by_id.values():
        lon_lat = photo_lon_lat(image)
        if lon_lat is None:
            continue
        if point_to_line_m(lon_lat[0], lon_lat[1], parts) <= max_dist_m:
            small = {}
            for field in keep_fields:
                if field in image:
                    small[field] = image[field]
            kept.append(small)

    # write to a temp file first, then rename, so a crash never leaves half a file
    tmp_file = cache_file + ".tmp"
    with open(tmp_file, "w") as f:
        json.dump({"segment_id": seg_id, "start_captured_at": start_captured_at,
                   "boxes": boxes, "requests": counts["requests"],
                   "full_requests": counts["full_requests"], "truncated": truncated,
                   "photos_in_boxes": len(images_by_id), "max_dist_m": max_dist_m,
                   "images": kept}, f)
    os.replace(tmp_file, cache_file)
    return None


def read_failed():
    """section id -> error text, from failed.json in the cache folder (empty if there is none)."""
    path = os.path.join(cache_dir, "failed.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_failed(failed):
    with open(os.path.join(cache_dir, "failed.json"), "w") as f:
        json.dump(failed, f, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-failed", action="store_true",
                        help="try the sections listed in failed.json again")
    args = parser.parse_args()

    load_dotenv(os.path.join(project_dir, ".env"))
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        log("MAPILLARY_TOKEN not found in .env. Stopping.")
        sys.exit(1)
    log("Mapillary token: found. Starting fetch (pid " + str(os.getpid()) + ")")

    # section lines
    with open(os.path.join(data_dir, "paser_detroit.geojson")) as f:
        features = json.load(f)["features"]
    geoms = {}
    for feature in features:
        geoms[str(feature["properties"]["objectid"])] = feature["geometry"]

    # test sample first, then the citywide sample (skip ids already listed)
    seg_ids = []
    for name in ["test_sample.csv", "coverage_sample.csv"]:
        sample = pd.read_csv(os.path.join(data_dir, name), dtype={"segment_id": str})
        for seg_id in sample["segment_id"]:
            if seg_id not in seg_ids:
                seg_ids.append(seg_id)

    os.makedirs(cache_dir, exist_ok=True)
    old_failed = read_failed()
    failed = {}  # failed in this run (or skipped because they failed before)
    total = len(seg_ids)
    cached = 0
    fetched = 0
    skipped_failed = 0
    no_line = 0
    log(f"Detroit: starting, {total} sampled sections (both samples), {len(old_failed)} failed before "
        f"({'trying them again' if args.retry_failed else 'skipping them, use --retry-failed to try again'})")

    for n, seg_id in enumerate(seg_ids, start=1):
        cache_file = os.path.join(cache_dir, f"{seg_id}.json")
        if os.path.exists(cache_file):
            cached += 1
        elif seg_id in old_failed and not args.retry_failed:
            skipped_failed += 1
            failed[seg_id] = old_failed[seg_id]
        else:
            parts = line_parts(geoms.get(seg_id))
            if len(parts) == 0:
                no_line += 1
            else:
                error = fetch_one(seg_id, parts, cache_file, token)
                if error == "auth":
                    log("Mapillary rejected the token (401/403). Stopping.")
                    write_failed(failed)
                    return
                if error is not None:
                    failed[seg_id] = error
                    api_errors.append((seg_id, error))
                    log(f"section {seg_id} failed: {error}")
                    write_failed(failed)
                else:
                    fetched += 1
        if n % log_every == 0 or n == total:
            log(f"{n}/{total} done (already cached {cached}, fetched {fetched}, "
                f"failed {len(failed) - skipped_failed}, skipped as failed before {skipped_failed}, "
                f"no line {no_line}), API calls so far {api_calls}, "
                f"full (2000) responses so far {full_requests}")

    write_failed(failed)
    log(f"ALL DONE. already cached {cached}, fetched now {fetched}, no line {no_line}, "
        f"failed {len(failed)} (listed in failed.json). "
        f"API calls this run: {api_calls}, full (2000) responses: {full_requests}, "
        f"errors logged: {len(api_errors)}")
    for seg_id, error in api_errors:
        log(f"  error: {seg_id} -> {error}")


if __name__ == "__main__":
    main()
