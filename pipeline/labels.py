"""Shared labeling rules for the road-surface photos.

Used by feasibility_nyc_sf.ipynb, feasibility_detroit.ipynb and download_photos.py, so the
notebooks' counts and the photos we download always follow the same rules.

Rules:
  - Classes: NYC systemrating good 8+, medium 6 to under 8, bad 1 to under 6.
             SF PCI good 70+, medium 50-69, bad under 50.
             Detroit PASER good 8-10, medium 5-7, bad 1-4.
  - A photo must be within max_distance_m of the segment line.
  - NYC / SF: photo taken on or after nyc_sf_start (the ratings start in 2018).
    The photo gets the rating closest in time (in whole calendar days), if it is within
    window_12m_days. A rating is skipped if a repaving (SF Treatment row) lies between the
    photo date and the rating date; then the next closest rating is tried.
  - Detroit: rating date = July 1 of evalyear, photo within detroit_window_days of it.
  - Photos whose nearest point on the line is within min_end_gap_m of a segment end are
    dropped (they often show the cross street).
  - A photo listed for several segments keeps the row closest to its line. If its rows
    disagree on the label, the photo is dropped.
  - Each segment counts for one class only: the class most of its usable photos have
    (photos with another label are dropped; a tie drops the segment).
"""
import os
import json
import math

import pandas as pd

meters_per_deg_lat = 111320.0
max_distance_m = 15
min_end_gap_m = 10
nyc_sf_start = pd.Timestamp("2018-01-01")
window_12m_days = 365
window_6m_days = 183
detroit_window_days = 365
class_order = ["good", "medium", "bad"]


# ---------- classes ----------

def nyc_class(rating):
    if rating >= 8:
        return "good"
    if rating >= 6:
        return "medium"
    if rating >= 1:
        return "bad"
    return None


def sf_class(pci):
    if pci >= 70:
        return "good"
    if pci >= 50:
        return "medium"
    return "bad"


def paser_class(value):
    if value >= 8:
        return "good"
    if value >= 5:
        return "medium"
    if value >= 1:
        return "bad"
    return None


# ---------- dates ----------

def photo_time(captured_at_ms):
    """Mapillary captured_at (ms since 1970, UTC) -> pandas Timestamp in UTC without a time zone."""
    return pd.Timestamp(captured_at_ms, unit="ms")


def day_gap(a, b):
    """Number of calendar days between two dates (always >= 0).
    Both are cut to the day first. (abs((a - b).days) is one day too big when a is before b,
    because .days rounds a negative time difference down.)"""
    return abs((pd.Timestamp(a).normalize() - pd.Timestamp(b).normalize()).days)


def detroit_rating_day(evalyear):
    """PASER only gives a year, so we use July 1 of that year."""
    return pd.Timestamp(int(evalyear), 7, 1)


def detroit_photo_ok(captured, evalyear):
    return day_gap(captured, detroit_rating_day(evalyear)) <= detroit_window_days


detroit_fresh_min_paser = 9  # PASER 9-10 = recently rebuilt / repaved


def detroit_fresh_photo_ok(paser, captured, rating_day):
    """Recently repaved Detroit roads (PASER 9-10): only photos taken on or after the rating day
    show the new surface. Earlier photos often show the old broken road or road works, so they
    are dropped. Other ratings always pass. (Used by the model code, not by the notebooks.)"""
    if paser < detroit_fresh_min_paser:
        return True
    return pd.Timestamp(captured).normalize() >= pd.Timestamp(rating_day).normalize()


def treatment_between(day_a, day_b, treatment_days):
    """True if a repaving date lies between the two dates (the end days count too)."""
    start = min(pd.Timestamp(day_a).normalize(), pd.Timestamp(day_b).normalize())
    end = max(pd.Timestamp(day_a).normalize(), pd.Timestamp(day_b).normalize())
    for t in treatment_days:
        if start <= t <= end:
            return True
    return False


def match_rating(captured, seg_ratings, treatment_days):
    """Find the rating closest in time to the photo, skipping ratings with a repaving in between.
    seg_ratings: list of (date, rating, class). treatment_days: list of dates (can be empty).
    Returns a dict with closest_rating, closest_class, rating_date, gap_days and
    treatment_skipped (how many closer ratings were skipped because of a repaving)."""
    captured = pd.Timestamp(captured).normalize()
    by_gap = []
    for rating_date, rating, rating_class in seg_ratings:
        by_gap.append((day_gap(captured, rating_date), rating_date, rating, rating_class))
    by_gap.sort(key=lambda item: item[0])
    skipped = 0
    for gap, rating_date, rating, rating_class in by_gap:
        if treatment_between(captured, rating_date, treatment_days):
            skipped += 1
            continue
        return {"closest_rating": rating, "closest_class": rating_class,
                "rating_date": pd.Timestamp(rating_date).strftime("%Y-%m-%d"),
                "gap_days": gap, "treatment_skipped": skipped}
    return {"closest_rating": None, "closest_class": None, "rating_date": None,
            "gap_days": None, "treatment_skipped": skipped}


# ---------- geometry ----------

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


def project_on_line(lon, lat, parts):
    """Project a point onto a (multi)line.
    Returns (position along the line in m, distance to the line in m, road bearing in degrees,
    distance in m from the nearest point to the closest end of its line part)."""
    lon0, lat0 = parts[0][0][0], parts[0][0][1]
    px, py = to_meters(lon, lat, lon0, lat0)
    best_dist = None
    best_along = 0.0
    best_bearing = 0.0
    best_end_gap = 0.0
    walked = 0.0  # length of the line before the current piece
    for points in parts:
        part_start = walked
        best_in_part = None  # position of the best point, if it is in this part
        if len(points) == 1:  # a part with a single point
            ax, ay = to_meters(points[0][0], points[0][1], lon0, lat0)
            d = math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
            if best_dist is None or d < best_dist:
                best_dist = d
                best_along = walked
                best_end_gap = 0.0
            continue
        for k in range(len(points) - 1):
            ax, ay = to_meters(points[k][0], points[k][1], lon0, lat0)
            bx, by = to_meters(points[k + 1][0], points[k + 1][1], lon0, lat0)
            dx = bx - ax
            dy = by - ay
            length = math.sqrt(dx * dx + dy * dy)
            if length == 0:
                d = math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
                if best_dist is None or d < best_dist:
                    best_dist = d
                    best_along = walked
                    best_in_part = walked
                continue
            t = ((px - ax) * dx + (py - ay) * dy) / (length * length)
            t = max(0.0, min(1.0, t))
            cx = ax + t * dx
            cy = ay + t * dy
            d = math.sqrt((px - cx) ** 2 + (py - cy) ** 2)
            if best_dist is None or d < best_dist:
                best_dist = d
                best_along = walked + t * length
                best_bearing = math.degrees(math.atan2(dx, dy)) % 360  # 0 = north, 90 = east
                best_in_part = best_along
            walked += length
        if best_in_part is not None:
            best_end_gap = min(best_in_part - part_start, walked - best_in_part)
    return best_along, best_dist, best_bearing, best_end_gap


def photo_lon_lat(image):
    """Use the computed (corrected) position if there is one, else the raw GPS one."""
    geom = image.get("computed_geometry") or image.get("geometry")
    if geom is None:
        return None
    return geom["coordinates"][0], geom["coordinates"][1]


def near_end(end_gap):
    """True if the photo's nearest point on the line is close to an end (cross-street photos)."""
    return end_gap < min_end_gap_m


# ---------- usable photos ----------

def dedupe_photos(photos, label_column):
    """A photo near a corner can show up for several segments. Keep the row closest to its
    line; drop the photo if its rows disagree on the label. Returns (photos, stats)."""
    photos = photos.sort_values(["image_id", "distance_m"], kind="stable")
    labels_per_photo = photos.groupby("image_id")[label_column].nunique()
    rows_per_photo = photos.groupby("image_id").size()
    conflict_ids = set(labels_per_photo[labels_per_photo > 1].index)
    kept = photos[~photos["image_id"].isin(conflict_ids)]
    kept = kept.drop_duplicates("image_id", keep="first")  # the closest row
    stats = {"photos_in_several_segments": int((rows_per_photo > 1).sum()),
             "dropped_label_conflict": len(conflict_ids)}
    return kept, stats


def one_class_per_segment(photos, label_column):
    """Each segment keeps only the photos of its main class (the label most of its photos have).
    A segment with a tie between classes is dropped. Returns (photos, stats)."""
    counts = photos.groupby(["segment_id", label_column]).size().reset_index(name="n")
    main_class = {}
    ties = 0
    for seg_id, group in counts.groupby("segment_id"):
        top = group["n"].max()
        winners = list(group[group["n"] == top][label_column])
        if len(winners) > 1:
            ties += 1
            continue
        main_class[seg_id] = winners[0]
    keep = []
    for seg_id, label in zip(photos["segment_id"], photos[label_column]):
        keep.append(main_class.get(seg_id) == label)
    kept = photos[keep]
    stats = {"segments_with_two_classes": int((counts.groupby("segment_id").size() > 1).sum()),
             "segments_dropped_tie": ties,
             "photos_dropped_minor_class": len(photos) - len(kept)}
    return kept, stats


def usable_photos(photos, label_column, start=None):
    """Apply the photo rules to a table with one row per (segment, photo).
    Needs columns segment_id, image_id, captured_at, distance_m, end_gap_m and label_column.
    start: drop photos taken before this date (NYC / SF: nyc_sf_start; Detroit: None).
    Returns (usable photos, dict with the number of photos dropped per rule)."""
    stats = {"rows": len(photos)}
    photos = photos[photos[label_column].notna()]
    stats["rows_with_label"] = len(photos)
    if start is not None:
        before = len(photos)
        photos = photos[pd.to_datetime(photos["captured_at"]) >= start]
        stats["dropped_before_start"] = before - len(photos)
    before = len(photos)
    photos = photos[photos["end_gap_m"] >= min_end_gap_m]
    stats["dropped_near_segment_end"] = before - len(photos)
    photos, dedupe_stats = dedupe_photos(photos, label_column)
    stats.update(dedupe_stats)
    photos, class_stats = one_class_per_segment(photos, label_column)
    stats.update(class_stats)
    stats["usable_photos"] = len(photos)
    return photos, stats


def segments_per_class(usable, label_column, thresholds=(1, 5, 20)):
    """Per class: segments with at least k usable photos (each segment is in one class only)."""
    per_segment = usable.groupby(["segment_id", label_column]).size().reset_index(name="n")
    rows = []
    for name in class_order:
        counts = per_segment[per_segment[label_column] == name]["n"]
        row = {"class": name}
        for k in thresholds:
            row[f"segs_{k}plus"] = int((counts >= k).sum())
        row["usable_photos"] = int(counts.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")


# ---------- Detroit photo table ----------

def detroit_photo_table(sample, geoms, cache_dir):
    """One row per (section, photo) for the Detroit sections in `sample`, with the label
    (the section's class) only when the photo is within detroit_window_days of July 1 of evalyear.
    geoms: section id -> GeoJSON geometry. cache_dir: folder with <section_id>.json caches."""
    rows = []
    for seg_id, evalyear, seg_class, paser in zip(sample["segment_id"], sample["evalyear"],
                                                  sample["class"], sample["paser"]):
        seg_id = str(seg_id)
        cache_file = os.path.join(str(cache_dir), seg_id + ".json")
        parts = line_parts(geoms.get(seg_id))
        if not os.path.exists(cache_file) or not parts:
            continue
        with open(cache_file) as f:
            images = json.load(f)["images"]
        rating_day = detroit_rating_day(evalyear)
        for image in images:
            lon_lat = photo_lon_lat(image)
            if lon_lat is None or image.get("captured_at") is None:
                continue
            captured = photo_time(image["captured_at"])
            along, dist, bearing, end_gap = project_on_line(lon_lat[0], lon_lat[1], parts)
            gap = day_gap(captured, rating_day)
            rows.append({
                "city": "Detroit", "segment_id": seg_id, "image_id": str(image["id"]),
                "captured_at": captured, "distance_m": round(dist, 1), "along_m": round(along, 1),
                "road_bearing": round(bearing, 1), "end_gap_m": round(end_gap, 1),
                "is_pano": bool(image.get("is_pano")), "compass_angle": image.get("compass_angle"),
                "computed_compass_angle": image.get("computed_compass_angle"),
                "rating": paser, "rating_date": rating_day.strftime("%Y-%m-%d"), "gap_days": gap,
                "label": seg_class if gap <= detroit_window_days else None,
            })
    columns = ["city", "segment_id", "image_id", "captured_at", "distance_m", "along_m", "road_bearing",
               "end_gap_m", "is_pano", "compass_angle", "computed_compass_angle", "rating",
               "rating_date", "gap_days", "label"]
    return pd.DataFrame(rows, columns=columns)


# ---------- proportions ----------

def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval for a proportion. Returns (low, high) as shares (0 to 1)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)
