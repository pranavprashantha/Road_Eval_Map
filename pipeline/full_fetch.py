"""Step 2a of the full-Detroit map: Mapillary photo METADATA for the whole city.

The city is covered by a grid of 0.01 x 0.01 degree cells (about 0.8 x 1.1 km). Only cells that
touch the city boundary are used. Each cell is searched with the Graph API image search
(bbox, start_captured_at 2023-01-01). A box that comes back full (2000 photos, the API's cap)
is split in 4 and searched again, down to max_depth (about 26 x 35 m). A box that is still full
at max_depth is kept as it is and counted as truncated. A box that keeps answering HTTP 500
(a few do, always the same ones) is split the same way; a smallest box that still answers 500
is skipped and counted (error_boxes).

One gzip cache file per cell: data/detroit_full/meta/cell_<i>_<j>.json.gz with compact rows
  [id, captured_at (ms), lon, lat, computed_compass_angle, compass_angle, is_pano]
(lon / lat = computed_geometry if there is one, else geometry). Cells with a cache file are
skipped, so the script can be stopped and re-run. Failed cells go to meta/failed.json and are
tried again on the next run.

Requests: a few threads, but at most 5 request starts per second in total. Retries on network
errors, 429 and 5xx (2, 4, 8 s). Stops everything on 401/403, or when too many cells fail in a
row (the API is having problems; we don't hammer it).

The token is read with python-dotenv and only sent in the Authorization header to
graph.mapillary.com. It is never printed or logged.

Run:  ~/.venvs/road-eval/bin/python pipeline/full_fetch.py [--pilot]
"""
import os
import sys
import json
import gzip
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from dotenv import load_dotenv

import full_common as fc

mapillary_url = "https://graph.mapillary.com/images"
mapillary_fields = "id,captured_at,computed_geometry,geometry,compass_angle,computed_compass_angle,is_pano"
mapillary_limit = 2000
start_captured_at = "2023-01-01T00:00:00Z"
request_timeout = (10, 90)
max_tries = 3
max_depth = 5
cell_deg = 0.01
grid_west = -83.29
grid_south = 42.25
threads = 16  # requests in flight; the pace() lock still allows at most 5 starts per second
max_failed_in_a_row = 5

meta_dir = fc.full_dir / "meta"
log = fc.make_logger("full_fetch")

pace_lock = threading.Lock()
stats_lock = threading.Lock()
last_call_time = [0.0]
stats = {"requests": 0, "full": 0, "truncated_boxes": 0, "errors": 0, "photos": 0, "error_boxes": 0}
stop_reason = [None]


def pace():
    """At most 5 request starts per second over all threads."""
    with pace_lock:
        wait = 0.2 - (time.time() - last_call_time[0])
        if wait > 0:
            time.sleep(wait)
        last_call_time[0] = time.time()


def search(session, box, token):
    """One image search. Returns (images, error text or None)."""
    params = {"fields": mapillary_fields, "bbox": ",".join(f"{v:.6f}" for v in box),
              "start_captured_at": start_captured_at, "limit": mapillary_limit}
    auth = {"Authorization": "OAuth " + token}
    error = None
    for attempt in range(1, max_tries + 1):
        if stop_reason[0] is not None:
            return [], "stopped"
        pace()
        with stats_lock:
            stats["requests"] += 1
        try:
            r = session.get(mapillary_url, params=params, headers=auth, timeout=request_timeout)
        except requests.RequestException as err:
            error = "network error (" + type(err).__name__ + ")"
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            try:
                return r.json().get("data", []), None
            except ValueError:
                error = "bad JSON"
                time.sleep(2 ** attempt)
                continue
        if r.status_code in (401, 403):
            stop_reason[0] = "auth"
            return [], "auth"
        error = "HTTP " + str(r.status_code)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        break
    with stats_lock:
        stats["errors"] += 1
    return [], error


def split4(box):
    west, south, east, north = box
    mx = (west + east) / 2
    my = (south + north) / 2
    return [[west, south, mx, my], [mx, south, east, my], [west, my, mx, north], [mx, my, east, north]]


def search_box(session, box, depth, token, found):
    """Search a box, split it if it is full. Adds photos to found (id -> row). Returns error or None."""
    images, error = search(session, box, token)
    if error == "HTTP 500":
        # A few boxes always answer 500 (probably one broken photo record in them).
        # Split such a box like a full one; at max_depth give up on that small box only.
        if depth < max_depth:
            for small in split4(box):
                error = search_box(session, small, depth + 1, token, found)
                if error is not None:
                    return error
            return None
        with stats_lock:
            stats["error_boxes"] += 1
        return None
    if error is not None:
        return error
    if len(images) >= mapillary_limit:
        with stats_lock:
            stats["full"] += 1
        if depth < max_depth:
            for small in split4(box):
                error = search_box(session, small, depth + 1, token, found)
                if error is not None:
                    return error
            return None
        with stats_lock:
            stats["truncated_boxes"] += 1
    for im in images:
        geom = im.get("computed_geometry") or im.get("geometry")
        if geom is None or im.get("captured_at") is None:
            continue
        found[str(im["id"])] = [str(im["id"]), int(im["captured_at"]),
                                round(geom["coordinates"][0], 7), round(geom["coordinates"][1], 7),
                                im.get("computed_compass_angle"), im.get("compass_angle"),
                                bool(im.get("is_pano"))]
    return None


def cell_box(i, j):
    return [grid_west + i * cell_deg, grid_south + j * cell_deg,
            grid_west + (i + 1) * cell_deg, grid_south + (j + 1) * cell_deg]


def city_cells(boundary, box=None):
    """Grid cells (i, j) that touch the city (or, with box, that lie inside that box)."""
    west, south, east, north = fc.city_bbox()
    cells = []
    i_max = int((east - grid_west) / cell_deg) + 1
    j_max = int((north - grid_south) / cell_deg) + 1
    outers, holes = boundary
    vertices = np.concatenate([p.vertices for p in outers])
    for i in range(i_max):
        for j in range(j_max):
            b = cell_box(i, j)
            if box is not None:
                mx = (b[0] + b[2]) / 2
                my = (b[1] + b[3]) / 2
                if fc.in_box(mx, my, box):
                    cells.append((i, j))
                continue
            # a 7 x 7 grid of test points, plus any boundary vertex inside the cell
            lons = []
            lats = []
            for a in range(7):
                for c in range(7):
                    lons.append(b[0] + (b[2] - b[0]) * a / 6)
                    lats.append(b[1] + (b[3] - b[1]) * c / 6)
            touches = fc.inside_city(lons, lats, boundary).any()
            if not touches:
                v = vertices
                touches = bool(((v[:, 0] >= b[0]) & (v[:, 0] <= b[2]) & (v[:, 1] >= b[1]) & (v[:, 1] <= b[3])).any())
            if touches:
                cells.append((i, j))
    return cells


def cache_path(i, j):
    return meta_dir / f"cell_{i}_{j}.json.gz"


def fetch_cell(i, j, token, session_holder):
    if stop_reason[0] is not None:
        return (i, j), "stopped"
    session = getattr(session_holder, "s", None)
    if session is None:
        session = requests.Session()
        session_holder.s = session
    found = {}
    req_before = stats["requests"]
    t0 = time.time()
    error = search_box(session, cell_box(i, j), 0, token, found)
    if error is not None:
        return (i, j), error
    tmp = str(cache_path(i, j)) + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump({"cell": [i, j], "box": cell_box(i, j), "start_captured_at": start_captured_at,
                   "seconds": round(time.time() - t0, 1), "requests_approx": stats["requests"] - req_before,
                   "photos": list(found.values())}, f)
    os.replace(tmp, cache_path(i, j))
    with stats_lock:
        stats["photos"] += len(found)
    return (i, j), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="only the pilot area")
    args = parser.parse_args()
    meta_dir.mkdir(parents=True, exist_ok=True)

    load_dotenv(fc.project_dir / ".env")
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        log("MAPILLARY_TOKEN not found. Stopping.")
        sys.exit(1)
    boundary = fc.load_boundary()
    cells = city_cells(boundary, fc.pilot_box if args.pilot else None)
    todo = [c for c in cells if not cache_path(*c).exists()]
    log(f"Start (pid {os.getpid()}, pilot={args.pilot}): {len(cells)} cells, {len(cells) - len(todo)} cached, "
        f"{len(todo)} to fetch. Token: found.")
    ok, text = fc.size_status()
    log("Size: " + text)
    if not ok:
        log("SIZE CAP REACHED before the fetch. Stopping.")
        return

    t0 = time.time()
    failed = {}
    done = 0
    in_a_row = 0
    session_holder = threading.local()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(fetch_cell, i, j, token, session_holder) for i, j in todo]
        for fut in futures:
            cell, error = fut.result()
            done += 1
            if error is None:
                in_a_row = 0
            elif error != "stopped":
                failed[f"{cell[0]}_{cell[1]}"] = error
                in_a_row += 1
                log(f"cell {cell} failed: {error}")
                if in_a_row >= max_failed_in_a_row and stop_reason[0] is None:
                    stop_reason[0] = f"{in_a_row} cells failed in a row"
            if done % 20 == 0 or done == len(todo):
                rate = stats["requests"] / max(time.time() - t0, 1)
                log(f"{done}/{len(todo)} cells, {stats['photos']} photos, {stats['requests']} requests "
                    f"({rate:.2f}/s), full {stats['full']}, truncated boxes {stats['truncated_boxes']}, "
                    f"errors {stats['errors']}, {fc.dir_bytes(meta_dir) / 1e6:.0f} MB metadata")
    with open(meta_dir / "failed.json", "w") as f:
        json.dump(failed, f, indent=1)
    if stop_reason[0] is not None:
        log(f"STOPPED: {stop_reason[0]}. Mapillary API problem, not retrying.")
    log(f"Done in {time.time() - t0:.0f} s. Failed cells: {len(failed)}. Requests {stats['requests']}, "
        f"full {stats['full']}, truncated boxes {stats['truncated_boxes']}, photos {stats['photos']}, "
        f"smallest boxes skipped after HTTP 500: {stats['error_boxes']}")


if __name__ == "__main__":
    main()
