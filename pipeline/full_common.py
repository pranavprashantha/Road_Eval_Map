"""Shared helpers for the full-Detroit map run (full_roads.py, full_fetch.py, full_photos.py,
model/infer_full.py, model/export_full.py).

Everything new goes under data/detroit_full/. The 10 GB size cap is checked here
(size_status), together with the free space on /home.
"""
import os
import json
import math
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
from matplotlib.path import Path as PolyPath

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data"
full_dir = data_dir / "detroit_full"
log_dir = project_dir / "pipeline" / "logs"
boundary_path = data_dir / "detroit" / "detroit_boundary.geojson"
paser_path = data_dir / "detroit" / "paser_detroit.geojson"
roads_path = full_dir / "roads.json"
export_images_dir = data_dir / "export" / "images"

size_cap_gb = 10.0      # data/detroit_full/ + data/export/images/ together
min_free_gb = 20.0      # stop if /home has less free space than this

meters_per_deg_lat = 111320.0
ref_lat = 42.37         # Detroit: flat x/y in meters around this latitude
ref_lon = -83.10
m_per_deg_lon = meters_per_deg_lat * math.cos(math.radians(ref_lat))

# pilot area (about 2.7 km2, Dexter-Linwood / Russell Woods: residential grid plus arterials)
pilot_box = [-83.13, 42.37, -83.10, 42.38]  # 3 grid cells of 0.01 deg


def make_logger(name):
    """Return a log(message) function that writes to pipeline/logs/<name>.log and stdout."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}.log"

    def log(message):
        line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + message
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


# ---------- flat coordinates ----------

def to_xy(lon, lat):
    """lon / lat (numbers or numpy arrays) -> x / y in meters around (ref_lon, ref_lat)."""
    x = (np.asarray(lon, dtype=np.float64) - ref_lon) * m_per_deg_lon
    y = (np.asarray(lat, dtype=np.float64) - ref_lat) * meters_per_deg_lat
    return x, y


def haversine_m(a, b):
    lon1, lat1 = math.radians(a[0]), math.radians(a[1])
    lon2, lat2 = math.radians(b[0]), math.radians(b[1])
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def line_length(coords):
    total = 0.0
    for i in range(len(coords) - 1):
        total += haversine_m(coords[i], coords[i + 1])
    return total


def densify(coords, step):
    """Points every `step` meters along a line (flat x/y), with the position along the line and
    the bearing of the piece they lie on (0 = north, 90 = east).
    Returns (xs, ys, along, bearing) as lists."""
    xs = []
    ys = []
    along = []
    bearing = []
    walked = 0.0
    for k in range(len(coords) - 1):
        ax, ay = to_xy(coords[k][0], coords[k][1])
        bx, by = to_xy(coords[k + 1][0], coords[k + 1][1])
        ax, ay, bx, by = float(ax), float(ay), float(bx), float(by)
        length = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
        if length == 0:
            continue
        b = math.degrees(math.atan2(bx - ax, by - ay)) % 360
        n = max(1, int(math.ceil(length / step)))
        for i in range(n):
            t = i / n
            xs.append(ax + t * (bx - ax))
            ys.append(ay + t * (by - ay))
            along.append(walked + t * length)
            bearing.append(b)
        walked += length
    # last point
    if len(coords) >= 2 and bearing:
        lx, ly = to_xy(coords[-1][0], coords[-1][1])
        xs.append(float(lx))
        ys.append(float(ly))
        along.append(walked)
        bearing.append(bearing[-1])
    return xs, ys, along, bearing


# ---------- city boundary ----------

def load_boundary():
    """Return (outer ring paths, hole paths) as matplotlib Paths in lon / lat."""
    with open(boundary_path) as f:
        data = json.load(f)
    outers = []
    holes = []
    for feature in data["features"]:
        g = feature["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            outers.append(PolyPath(np.array(poly[0])[:, :2]))
            for ring in poly[1:]:
                holes.append(PolyPath(np.array(ring)[:, :2]))
    return outers, holes


def inside_city(lons, lats, boundary):
    """Boolean array: True where the point is inside the city (not in a hole)."""
    outers, holes = boundary
    pts = np.column_stack([np.asarray(lons, dtype=float), np.asarray(lats, dtype=float)])
    inside = np.zeros(len(pts), dtype=bool)
    for p in outers:
        inside |= p.contains_points(pts)
    for p in holes:
        inside &= ~p.contains_points(pts)
    return inside


def city_bbox():
    outers, _ = load_boundary()
    lons = np.concatenate([p.vertices[:, 0] for p in outers])
    lats = np.concatenate([p.vertices[:, 1] for p in outers])
    return [float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max())]


# ---------- roads ----------

def load_roads():
    with open(roads_path) as f:
        return json.load(f)["roads"]


def in_box(lon, lat, box):
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


def road_mid(coords):
    return coords[len(coords) // 2]


# ---------- size guard ----------

def dir_bytes(folder):
    total = 0
    if not Path(folder).exists():
        return 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def size_status(extra_bytes=0):
    """Return (ok, text). ok is False if data/detroit_full/ + data/export/images/ plus
    extra_bytes would pass the 10 GB cap, or /home has under 20 GB free."""
    used = dir_bytes(full_dir) + dir_bytes(export_images_dir)
    free = shutil.disk_usage(str(project_dir)).free
    text = f"data used {used / 1e9:.2f} GB (cap {size_cap_gb:.0f}), /home free {free / 1e9:.0f} GB"
    if used + extra_bytes > size_cap_gb * 1e9:
        return False, text
    if free < min_free_gb * 1e9:
        return False, text
    return True, text
