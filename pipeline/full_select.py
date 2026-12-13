"""Step 2b + 3 of the full-Detroit map: assign photos to roads and pick the photos to download.

Reads the cell caches from full_fetch.py (data/detroit_full/meta/) and the roads from
full_roads.py (data/detroit_full/roads.json). No API calls.

Assignment (one road per photo, the closest one):
  - Roads are sampled every sample_m meters (flat x / y), the photo goes to the road of the
    nearest sample. Its distance, position along the road and the road bearing at that spot
    come from that sample (error under 1 m).
  - Kept if within labels.max_distance_m (15 m) of the road and not within labels.min_end_gap_m
    (10 m) of either end of it (those often show the cross street).
  - Normal (non-pano) photos must face along the road: computed_compass_angle if known, else
    compass_angle, within 30 degrees of the road bearing (either direction).
    Panos are always kept; the crop turns them to the road later.
Selection for the map (per road, up to max_per_road):
  panos first, then newest first; a photo is skipped if it is within min_gap_m (10 m along the
  road) of a photo already picked. No rating-date rules (those were only for the evaluation).
The download order is rank by rank (every road's 1st photo, then every road's 2nd, ...), so if the
size cap stops the download early, coverage stays wide.

Writes data/detroit_full/selection.csv (or selection_pilot.csv with --pilot: only roads whose
middle point is in the pilot box) and data/detroit_full/road_photo_counts.csv.

Run:  ~/.venvs/road-eval/bin/python pipeline/full_select.py [--pilot]
"""
import gzip
import json
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import full_common as fc
import labels
import download_photos as dp

sample_m = 2.0
max_per_road = 8
min_gap_m = 10.0

log = fc.make_logger("full_select")


def road_samples(roads):
    xs = []
    ys = []
    owner = []
    along = []
    bearing = []
    road_len = []
    for i, r in enumerate(roads):
        x, y, a, b = fc.densify(r["coords"], sample_m)
        xs.extend(x)
        ys.extend(y)
        along.extend(a)
        bearing.extend(b)
        owner.extend([i] * len(x))
        road_len.append(a[-1] if a else 0.0)
    return (cKDTree(np.column_stack([xs, ys])), np.array(owner), np.array(along),
            np.array(bearing), np.array(road_len))


def load_cell(path):
    with gzip.open(path, "rt") as f:
        rows = json.load(f)["photos"]
    n = len(rows)
    ids = np.zeros(n, dtype=np.int64)
    captured = np.zeros(n, dtype=np.int64)
    lon = np.zeros(n)
    lat = np.zeros(n)
    computed = np.full(n, np.nan)
    compass = np.full(n, np.nan)
    pano = np.zeros(n, dtype=bool)
    for k, r in enumerate(rows):
        ids[k] = int(r[0])
        captured[k] = r[1]
        lon[k] = r[2]
        lat[k] = r[3]
        if r[4] is not None:
            computed[k] = r[4]
        if r[5] is not None:
            compass[k] = r[5]
        pano[k] = r[6]
    return ids, captured, lon, lat, computed, compass, pano


def angle_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    roads = fc.load_roads()
    tree, owner, s_along, s_bearing, road_len = road_samples(roads)
    log(f"{len(roads)} roads, {len(owner)} road samples")

    cells = sorted((fc.full_dir / "meta").glob("cell_*.json.gz"))
    parts = []
    seen = set()
    n_photos = 0
    counts = {"in_cache": 0, "duplicate": 0, "far": 0, "near_end": 0, "flat_not_facing": 0, "eligible": 0}
    for path in cells:
        ids, captured, lon, lat, computed, compass, pano = load_cell(path)
        counts["in_cache"] += len(ids)
        # drop ids already seen in another cell (a photo right on a cell edge)
        fresh = np.array([i not in seen for i in ids], dtype=bool)
        counts["duplicate"] += int((~fresh).sum())
        for i in ids[fresh]:
            seen.add(int(i))
        x, y = fc.to_xy(lon, lat)
        dist, idx = tree.query(np.column_stack([x, y]), distance_upper_bound=labels.max_distance_m)
        near = fresh & np.isfinite(dist)
        counts["far"] += int((fresh & ~near).sum())
        idx = np.where(near, idx, 0)
        road = owner[idx]
        along = s_along[idx]
        bearing = s_bearing[idx]
        end_gap = np.minimum(along, road_len[road] - along)
        ok_end = end_gap >= labels.min_end_gap_m
        counts["near_end"] += int((near & ~ok_end).sum())
        heading = np.where(np.isnan(computed), compass, computed)
        diff = np.minimum(angle_diff(heading, bearing), angle_diff(heading, bearing + 180))
        facing = pano | (~np.isnan(heading) & (diff <= dp.max_angle_diff))
        counts["flat_not_facing"] += int((near & ok_end & ~facing).sum())
        keep = near & ok_end & facing
        counts["eligible"] += int(keep.sum())
        parts.append(pd.DataFrame({
            "road_idx": road[keep], "image_id": ids[keep], "captured_ms": captured[keep],
            "is_pano": pano[keep], "compass_angle": compass[keep], "computed_compass_angle": computed[keep],
            "road_bearing": np.round(bearing[keep], 1), "along_m": np.round(along[keep], 1),
            "distance_m": np.round(dist[keep], 1)}))
        n_photos += len(ids)
    cand = pd.concat(parts, ignore_index=True)
    log(f"{len(cells)} cells, photos: {counts}")

    if args.pilot:
        pilot_roads = set()
        for i, r in enumerate(roads):
            if fc.in_box(*fc.road_mid(r["coords"]), fc.pilot_box):
                pilot_roads.add(i)
        cand = cand[cand["road_idx"].isin(pilot_roads)]
        road_set = sorted(pilot_roads)
    else:
        road_set = list(range(len(roads)))

    # panos first, then newest first
    cand = cand.sort_values(["road_idx", "is_pano", "captured_ms"], ascending=[True, False, False])
    picked_rows = []
    eligible_per_road = cand.groupby("road_idx").size()
    for road_idx, group in cand.groupby("road_idx", sort=False):
        picked_along = []
        rank = 0
        for row in group.itertuples(index=False):
            if rank >= max_per_road:
                break
            too_close = False
            for a in picked_along:
                if abs(row.along_m - a) < min_gap_m:
                    too_close = True
                    break
            if too_close:
                continue
            picked_along.append(row.along_m)
            picked_rows.append((road_idx, rank, row))
            rank += 1

    out = []
    for road_idx, rank, row in picked_rows:
        out.append({"segment_id": roads[road_idx]["segment_id"], "rank": rank, "image_id": str(row.image_id),
                    "captured_at": pd.Timestamp(int(row.captured_ms), unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
                    "is_pano": bool(row.is_pano),
                    "compass_angle": "" if np.isnan(row.compass_angle) else round(float(row.compass_angle), 1),
                    "computed_compass_angle": "" if np.isnan(row.computed_compass_angle)
                    else round(float(row.computed_compass_angle), 1),
                    "road_bearing": row.road_bearing, "along_m": row.along_m, "distance_m": row.distance_m})
    sel = pd.DataFrame(out)
    sel = sel.sort_values(["rank", "segment_id"], kind="stable")
    name = "selection_pilot.csv" if args.pilot else "selection.csv"
    sel.to_csv(fc.full_dir / name, index=False)

    per_road = sel.groupby("segment_id").size()
    n_roads = len(road_set)
    with_photo = len(per_road)
    miles_all = sum(roads[i]["length_m"] for i in road_set) / 1609.344
    covered = set(per_road.index)
    miles_cov = sum(roads[i]["length_m"] for i in road_set if roads[i]["segment_id"] in covered) / 1609.344
    log(f"{'PILOT ' if args.pilot else ''}roads {n_roads} ({miles_all:.1f} mi), with 1+ eligible photo "
        f"{with_photo} ({miles_cov:.1f} mi). Selected {len(sel)} photos "
        f"({100 * sel['is_pano'].mean():.0f}% panos), mean {len(sel) / max(n_roads, 1):.2f} per road, "
        f"eligible per covered road median {int(eligible_per_road.median()) if len(eligible_per_road) else 0}")
    log(f"Selected per road: {per_road.value_counts().sort_index().to_dict()}")
    years = pd.to_datetime(sel["captured_at"]).dt.year.value_counts().sort_index().to_dict()
    log(f"Selected photo years: {years}")
    if not args.pilot:
        rows = []
        for i in road_set:
            sid = roads[i]["segment_id"]
            rows.append({"segment_id": sid, "eligible": int(eligible_per_road.get(i, 0)),
                         "selected": int(per_road.get(sid, 0))})
        pd.DataFrame(rows).to_csv(fc.full_dir / "road_photo_counts.csv", index=False)


if __name__ == "__main__":
    main()
