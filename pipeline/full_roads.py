"""Step 1 of the full-Detroit map: the road set.

1. Every PASER section in data/detroit/paser_detroit.geojson (already clipped to the city).
   A MultiLineString is split into <id>-0, <id>-1, ... so every id is unique.
2. OSM drivable streets inside the city (Overpass, cached in data/detroit_full/osm_overpass.json):
   highway = motorway, trunk, primary, secondary, tertiary (+ their _link), unclassified,
   residential, living_street. No service / track / footway.
   - Ways are split at intersections (a node used by 2+ ways), then pieces longer than
     split_over_m are cut into equal pieces of about piece_m.
   - A piece is dropped if most of it (over covered_share of its points) lies within
     covered_m of a PASER line (PASER already has that street).
   - A piece is kept only if its middle point is inside the city boundary.
3. PASER sections get the OSM way they lie on (if most of their points are within covered_m
   of one way): osm_way_id and osm_smoothness. Otherwise both stay null.

Writes data/detroit_full/roads.json and logs the miles to pipeline/logs/full_roads.log.

Run:  ~/.venvs/road-eval/bin/python pipeline/full_roads.py
"""
import json
import math
import time

import numpy as np
import requests
from scipy.spatial import cKDTree

import full_common as fc

overpass_url = "https://overpass-api.de/api/interpreter"
overpass_path = fc.full_dir / "osm_overpass.json"
highway_types = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                 "residential", "living_street", "motorway_link", "trunk_link", "primary_link",
                 "secondary_link", "tertiary_link"]
covered_m = 15.0
covered_share = 0.5
sample_step_m = 5.0
split_over_m = 200.0
piece_m = 150.0
nfc_to_highway = {1: "motorway", 2: "trunk", 3: "primary", 4: "secondary", 5: "tertiary",
                  6: "unclassified", 7: "residential"}

log = fc.make_logger("full_roads")


def fetch_overpass():
    """Download the OSM ways once (cached)."""
    if overpass_path.exists():
        log("Overpass: using the cached file")
        with open(overpass_path) as f:
            return json.load(f)
    west, south, east, north = fc.city_bbox()
    pattern = "^(" + "|".join(highway_types) + ")$"
    query = (f'[out:json][timeout:300];'
             f'way["highway"~"{pattern}"]({south:.5f},{west:.5f},{north:.5f},{east:.5f});'
             f'out body;>;out skel qt;')
    log("Overpass: downloading drivable ways in the city bbox")
    headers = {"User-Agent": "road-eval-map/0.1 (research script)"}
    for attempt in range(1, 4):
        try:
            r = requests.post(overpass_url, data={"data": query}, headers=headers, timeout=(20, 400))
        except requests.RequestException as err:
            log(f"Overpass: network error ({type(err).__name__}), try {attempt}")
            time.sleep(30 * attempt)
            continue
        if r.status_code == 200:
            data = r.json()
            fc.full_dir.mkdir(parents=True, exist_ok=True)
            with open(overpass_path, "w") as f:
                json.dump(data, f)
            return data
        log(f"Overpass: HTTP {r.status_code}, try {attempt}")
        time.sleep(30 * attempt)
    raise SystemExit("Overpass failed")


def split_piece(coords, length):
    """Cut a line into ceil(length / piece_m) pieces of equal length (new points interpolated)."""
    n = int(math.ceil(length / piece_m))
    if n <= 1:
        return [coords]
    # cumulative length at every point
    cum = [0.0]
    for i in range(len(coords) - 1):
        cum.append(cum[-1] + fc.haversine_m(coords[i], coords[i + 1]))
    total = cum[-1]
    cuts = [total * k / n for k in range(1, n)]
    pieces = []
    current = [coords[0]]
    c = 0
    for i in range(len(coords) - 1):
        while c < len(cuts) and cum[i] <= cuts[c] <= cum[i + 1]:
            seg = cum[i + 1] - cum[i]
            t = 0.0 if seg == 0 else (cuts[c] - cum[i]) / seg
            p = [coords[i][0] + t * (coords[i + 1][0] - coords[i][0]),
                 coords[i][1] + t * (coords[i + 1][1] - coords[i][1])]
            current.append(p)
            pieces.append(current)
            current = [p]
            c += 1
        current.append(coords[i + 1])
    pieces.append(current)
    out = []
    for p in pieces:
        if len(p) >= 2:
            out.append(p)
    return out


def osm_pieces(data):
    """Split the OSM ways at intersections and into block-length pieces."""
    nodes = {}
    ways = []
    for el in data["elements"]:
        if el["type"] == "node":
            nodes[el["id"]] = (el["lon"], el["lat"])
        elif el["type"] == "way":
            ways.append(el)
    use_count = {}
    for w in ways:
        for n in w["nodes"]:
            use_count[n] = use_count.get(n, 0) + 1
    pieces = []
    for w in ways:
        tags = w.get("tags", {})
        ids = [n for n in w["nodes"] if n in nodes]
        if len(ids) < 2:
            continue
        # split at nodes shared with another way (inner nodes only)
        parts = []
        current = [ids[0]]
        for n in ids[1:]:
            current.append(n)
            if use_count.get(n, 0) >= 2 and n != ids[-1]:
                parts.append(current)
                current = [n]
        parts.append(current)
        for part in parts:
            coords = [list(nodes[n]) for n in part]
            length = fc.line_length(coords)
            if length < 1.0:
                continue
            if length > split_over_m:
                sub = split_piece(coords, length)
            else:
                sub = [coords]
            for s in sub:
                pieces.append({"osm_way_id": int(w["id"]), "coords": s,
                               "road_name": tags.get("name") or tags.get("ref"),
                               "highway": tags.get("highway"),
                               "osm_smoothness": tags.get("smoothness")})
    return pieces, ways, nodes


def paser_roads():
    with open(fc.paser_path) as f:
        features = json.load(f)["features"]
    roads = []
    for feat in features:
        props = feat["properties"]
        geom = feat["geometry"]
        if geom is None:
            continue
        sid = str(props["objectid"])
        if geom["type"] == "LineString":
            parts = [(f"det_{sid}", geom["coordinates"])]
        else:
            parts = []
            for k, part in enumerate(geom["coordinates"]):
                parts.append((f"det_{sid}-{k}", part))
        name = props.get("strname")
        if not isinstance(name, str) or not name.strip():
            name = None
        for seg_id, coords in parts:
            coords = [[float(c[0]), float(c[1])] for c in coords]
            if len(coords) < 2:
                continue
            roads.append({"segment_id": seg_id, "source": "paser", "paser_objectid": int(props["objectid"]),
                          "coords": coords, "road_name": name,
                          "highway": nfc_to_highway.get(props.get("nfc"), "road"),
                          "osm_way_id": None, "osm_smoothness": None})
    return roads


def sample_tree(lines):
    """KD-tree over points every sample_step_m along a list of lines; also returns the line index
    of every point."""
    xs = []
    ys = []
    owner = []
    for i, coords in enumerate(lines):
        x, y, _, _ = fc.densify(coords, sample_step_m)
        xs.extend(x)
        ys.extend(y)
        owner.extend([i] * len(x))
    return cKDTree(np.column_stack([xs, ys])), np.array(owner)


def main():
    t0 = time.time()
    fc.full_dir.mkdir(parents=True, exist_ok=True)
    boundary = fc.load_boundary()
    paser = paser_roads()
    log(f"PASER: {len(paser)} segments")

    data = fetch_overpass()
    pieces, ways, nodes = osm_pieces(data)
    log(f"OSM: {len(ways)} ways, {len(nodes)} nodes -> {len(pieces)} pieces after splitting")

    # keep pieces whose middle point is in the city
    mids = [fc.road_mid(p["coords"]) for p in pieces]
    inside = fc.inside_city([m[0] for m in mids], [m[1] for m in mids], boundary)
    pieces = [p for p, ok in zip(pieces, inside) if ok]
    log(f"OSM: {len(pieces)} pieces inside the city")

    # drop pieces that PASER already covers
    paser_tree, _ = sample_tree([r["coords"] for r in paser])
    kept = []
    for p in pieces:
        x, y, _, _ = fc.densify(p["coords"], sample_step_m)
        d, _ = paser_tree.query(np.column_stack([x, y]))
        if (d <= covered_m).mean() <= covered_share:
            kept.append(p)
    log(f"OSM: {len(pieces) - len(kept)} pieces dropped as covered by PASER, {len(kept)} added")

    # PASER sections: which OSM way do they lie on?
    all_pieces_tree, owner = sample_tree([p["coords"] for p in pieces])
    smoothness = {}
    for p in pieces:
        smoothness[p["osm_way_id"]] = p["osm_smoothness"]
    matched = 0
    for r in paser:
        x, y, _, _ = fc.densify(r["coords"], sample_step_m)
        d, idx = all_pieces_tree.query(np.column_stack([x, y]))
        close = d <= covered_m
        if close.mean() <= covered_share:
            continue
        counts = {}
        for k in idx[close]:
            way = pieces[owner[k]]["osm_way_id"]
            counts[way] = counts.get(way, 0) + 1
        best = max(counts, key=counts.get)
        if counts[best] > covered_share * len(d):
            r["osm_way_id"] = best
            r["osm_smoothness"] = smoothness[best]
            matched += 1
    log(f"PASER segments matched to an OSM way: {matched} of {len(paser)}")

    # number the OSM pieces per way
    roads = list(paser)
    per_way = {}
    for p in kept:
        k = per_way.get(p["osm_way_id"], 0)
        per_way[p["osm_way_id"]] = k + 1
        roads.append({"segment_id": f"osm_{p['osm_way_id']}_{k}", "source": "osm", "paser_objectid": None,
                      "coords": p["coords"], "road_name": p["road_name"], "highway": p["highway"],
                      "osm_way_id": p["osm_way_id"], "osm_smoothness": p["osm_smoothness"]})
    for r in roads:
        r["length_m"] = round(fc.line_length(r["coords"]), 1)
    ids = [r["segment_id"] for r in roads]
    assert len(set(ids)) == len(ids), "duplicate segment ids"

    miles_paser = sum(r["length_m"] for r in roads if r["source"] == "paser") / 1609.344
    miles_osm = sum(r["length_m"] for r in roads if r["source"] == "osm") / 1609.344
    by_type = {}
    for r in roads:
        if r["source"] == "osm":
            by_type[r["highway"]] = by_type.get(r["highway"], 0) + 1
    log(f"Roads: {len(roads)} total ({len(paser)} PASER, {len(kept)} OSM). Miles: PASER {miles_paser:.1f}, "
        f"OSM added {miles_osm:.1f}, total {miles_paser + miles_osm:.1f}")
    log(f"OSM added by highway type: {by_type}")
    with open(fc.roads_path, "w") as f:
        json.dump({"miles_paser": round(miles_paser, 1), "miles_osm": round(miles_osm, 1),
                   "roads": roads}, f)
    log(f"Saved {fc.roads_path.relative_to(fc.project_dir)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
