"""Step 8 of the full-Detroit map: export every road for the StreetGrade map (BACKEND_CONTRACT.md).

Needs full_roads.py, full_photos.py and infer_full.py to have run. Local files only.

Roads: data/detroit_full/roads.json = every PASER section (det_<objectid>, -k for split parts)
plus the OSM streets PASER does not cover (osm_<way id>_<k>). Rated roads come from
data/detroit_full/road_grades.csv; all others are unrated (condition / score / confidence null,
image_count 0, images []).

images[]: the road's most recent usable photos (whose 384 px crop was kept), each with its own
predicted condition, confidence (top class probability) and capture date. The cap per road
starts at max_images and is lowered until the file is under max_file_mb (the UI's limit).
With about 47,000 roads the file is about 16 MB without any photos, and each listed photo
adds about 90 bytes, so with ~40,000 rated roads only 1 photo per road fits under 20 MB
(2 per road = 23.5 MB, 6 per road = 34.5 MB). To save space: coordinates are rounded to
5 decimals (about 1 m), length_m to whole metres, and photo file names are short:
/images/<base-36 number>.jpg. data/export/image_index.csv maps every file to its Mapillary
image id (for attribution / links back to Mapillary).
Only the referenced crops are copied to data/export/images/ (the folder must not hold other
.jpg files; this script never deletes anything). road_segments_700.geojson (the earlier
712-road export) and images_700/ are left as they are.

osm_smoothness is left out when OSM has no smoothness tag (the field is optional).

Writes data/export/road_segments.geojson, data/export/images/, data/export/image_index.csv,
data/export/validation.json.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/export_full.py
"""
import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

import common
import infer_detroit

sys.path.append(str(Path(__file__).resolve().parent.parent))
import full_common as fc  # noqa: E402

export_dir = common.data_dir / "export"
image_dir = export_dir / "images"
out_path = export_dir / "road_segments.geojson"
max_images = 6
max_file_mb = 20.0
coord_decimals = 5
model_version = ("detroit-v2: CLIP ViT-L/14 (global + 6 road tiles) logistic probe, SF-trained, "
                 "Detroit-calibrated; all Detroit roads, Mapillary photos 2023+")
detroit_box = (-83.32, 42.24, -82.89, 42.46)  # city boundary bbox plus a small margin


def round_coords(coords, decimals):
    out = []
    for c in coords:
        p = [round(float(c[0]), decimals), round(float(c[1]), decimals)]
        if not out or p != out[-1]:
            out.append(p)
    return out


def clean_coords(coords):
    """Round to coord_decimals and drop repeated points. A very short road that would shrink to
    a single point keeps 6 decimals."""
    out = round_coords(coords, coord_decimals)
    if len(out) < 2:
        out = round_coords(coords, 6)
    return out


def r2(x):
    return None if x is None else round(float(x), 2)


def short_name(number):
    """0 -> '0', 35 -> 'z', 36 -> '10' (base 36)."""
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    text = ""
    while True:
        text = digits[number % 36] + text
        number = number // 36
        if number == 0:
            return text


def image_names(photos_by_road, cap):
    """Mapillary image id -> short file name, for the photos that are listed with this cap."""
    ids = []
    for sid in sorted(photos_by_road):
        for p in photos_by_road[sid][:cap]:
            ids.append(p["image_id"])
    names = {}
    for k, image_id in enumerate(sorted(ids)):
        names[image_id] = short_name(k) + ".jpg"
    return names


def build_collection(roads, grades, photos_by_road, cap, names):
    features = []
    for r in roads:
        sid = r["segment_id"]
        rated = sid in grades.index
        images = []
        if rated:
            g = grades.loc[sid]
            photos = photos_by_road.get(sid)
            if photos is not None:
                for p in photos[:cap]:
                    images.append({"url": "/images/" + names[p["image_id"]], "condition": p["condition"],
                                   "confidence": r2(p["confidence"]), "captured_at": p["captured_at"][:10]})
        coords = clean_coords(r["coords"])
        props = {
            "segment_id": sid,
            "osm_way_id": r["osm_way_id"],
            "road_name": r["road_name"],
            "highway": r["highway"],
            "length_m": int(round(r["length_m"])),
            "condition": g["condition"] if rated else None,
            "score": int(round(g["score"])) if rated else None,
            "confidence": r2(g["confidence"]) if rated else None,
            "image_count": int(g["image_count"]) if rated else 0,
            "images": images,
        }
        if r.get("osm_smoothness"):
            props["osm_smoothness"] = r["osm_smoothness"]
        features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                         "properties": props})
    xs = [c[0] for feat in features for c in feat["geometry"]["coordinates"]]
    ys = [c[1] for feat in features for c in feat["geometry"]["coordinates"]]
    bbox = [round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6)]
    rated_count = sum(1 for feat in features if feat["properties"]["condition"] is not None)
    return {
        "type": "FeatureCollection",
        "bbox": bbox,
        "metadata": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_version": model_version,
            "region": "Detroit, MI",
            "bbox": bbox,
            "segment_count": len(features),
            "rated_count": rated_count,
            "images_per_road_max": cap,
            "note": "Conditions are model ESTIMATES from street photos, not official ratings. "
                    "Photos: Mapillary contributors, CC BY-SA 4.0.",
        },
        "features": features,
    }


def is_valid(feature):
    g = feature["geometry"]
    if g["type"] != "LineString" or len(g["coordinates"]) < 2:
        return False
    props = feature["properties"]
    if not isinstance(props["segment_id"], str):
        return False
    if props["condition"] is not None and props["condition"] not in infer_detroit.condition_names:
        return False
    return True


def main():
    roads = fc.load_roads()
    grades = pd.read_csv(fc.full_dir / "road_grades.csv", dtype={"segment_id": str}).set_index("segment_id")
    photos = pd.read_csv(fc.full_dir / "photo_preds.csv", dtype={"image_id": str, "segment_id": str})
    photos = photos[photos["crop_kept"].astype(str) == "True"]
    photos = photos.sort_values(["segment_id", "captured_at"], ascending=[True, False])
    photos_by_road = {}
    for row in photos.to_dict("records"):
        photos_by_road.setdefault(row["segment_id"], []).append(row)

    cap = max_images
    while True:
        names = image_names(photos_by_road, cap)
        collection = build_collection(roads, grades, photos_by_road, cap, names)
        text = json.dumps(collection, separators=(",", ":"))
        size_mb = len(text.encode()) / 1e6
        print(f"images per road {cap}: {size_mb:.2f} MB")
        if size_mb < max_file_mb or cap == 0:
            break
        cap -= 1
    with open(out_path, "w") as f:
        f.write(text)

    # images: copy the referenced crops under their short names (nothing is deleted here)
    image_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(names.values())
    stale = 0
    for path in image_dir.glob("*.jpg"):
        if path.name not in wanted:
            stale += 1
    if stale > 0:
        print(f"WARNING: {image_dir} holds {stale} .jpg files that the geojson does not use "
              f"(empty the folder first for a clean export)")
    index_rows = []
    for image_id, name in sorted(names.items(), key=lambda item: item[1]):
        shutil.copyfile(fc.full_dir / "crops" / f"{image_id}.jpg", image_dir / name)
        index_rows.append({"file": name, "mapillary_image_id": image_id,
                           "mapillary_url": f"https://www.mapillary.com/app/?pKey={image_id}"})
    pd.DataFrame(index_rows).to_csv(export_dir / "image_index.csv", index=False)
    print(f"images: {len(names)} copied, {stale} other .jpg files in the folder")
    validate(cap, photos)


def validate(cap, photos):
    """Checks the written file against the UI rules and writes data/export/validation.json.
    photos = the usable photos (photo_preds.csv rows) behind the grades."""
    with open(out_path) as f:
        data = json.load(f)
    feats = data["features"]
    ids = [ft["properties"]["segment_id"] for ft in feats]
    bad = [ft for ft in feats if not is_valid(ft)]
    city = fc.city_bbox()
    out_of_box = 0
    out_of_city_bbox = 0
    boundary = fc.load_boundary()
    mids = []
    for ft in feats:
        coords = ft["geometry"]["coordinates"]
        for lon, lat in coords:
            if not (detroit_box[0] <= lon <= detroit_box[2] and detroit_box[1] <= lat <= detroit_box[3]):
                out_of_box += 1
                break
        for lon, lat in coords:
            if not (city[0] <= lon <= city[2] and city[1] <= lat <= city[3]):
                out_of_city_bbox += 1
                break
        mids.append(coords[len(coords) // 2])
    inside = fc.inside_city([m[0] for m in mids], [m[1] for m in mids], boundary)
    rated = [ft for ft in feats if ft["properties"]["condition"] is not None]
    unrated = [ft for ft in feats if ft["properties"]["condition"] is None]
    for ft in unrated:
        p = ft["properties"]
        assert p["score"] is None and p["confidence"] is None and p["image_count"] == 0 and p["images"] == []
    no_images = 0
    for ft in rated:
        p = ft["properties"]
        assert 0 <= p["score"] <= 100 and 0 <= p["confidence"] <= 1 and p["image_count"] >= 1
        assert len(p["images"]) <= cap
        if not p["images"]:
            no_images += 1
        for im in p["images"]:
            assert im["url"].startswith("/images/") and im["url"].endswith(".jpg"), im["url"]
            assert (export_dir / im["url"].lstrip("/")).exists(), im["url"]
            assert im["condition"] in infer_detroit.condition_names
            assert 0 <= im["confidence"] <= 1 and len(im["captured_at"]) == 10
    for ft in feats:
        p = ft["properties"]
        assert isinstance(p["highway"], str) and p["length_m"] >= 0
        assert p["road_name"] is None or isinstance(p["road_name"], str)
        if p["segment_id"].startswith("osm_"):
            assert isinstance(p["osm_way_id"], int)
    assert "sample" not in data["metadata"] or data["metadata"]["sample"] is False

    def miles(items):
        return round(sum(ft["properties"]["length_m"] for ft in items) / 1609.344, 1)

    per_condition = {}
    for name in infer_detroit.condition_names:
        items = [ft for ft in rated if ft["properties"]["condition"] == name]
        per_condition[name] = {"roads": len(items), "miles": miles(items)}
    paser = [ft for ft in feats if ft["properties"]["segment_id"].startswith("det_")]
    osm = [ft for ft in feats if ft["properties"]["segment_id"].startswith("osm_")]
    paser_rated = [ft for ft in paser if ft["properties"]["condition"]]
    osm_rated = [ft for ft in osm if ft["properties"]["condition"]]
    image_files = list(image_dir.glob("*.jpg"))
    dates = [im["captured_at"] for ft in rated for im in ft["properties"]["images"]]
    report = {"features": len(feats), "unique_ids": len(set(ids)) == len(ids), "invalid": len(bad),
              "outside_detroit_box": out_of_box,
              "city_bbox": [round(c, 5) for c in city],
              "roads_with_a_point_outside_city_bbox": out_of_city_bbox,
              "middle_point_outside_city": int((~inside).sum()),
              "rated": len(rated), "unrated": len(unrated),
              "unrated_all_null": True,
              "rated_without_images_listed": no_images,
              "per_condition": per_condition,
              "paser_roads": len(paser), "paser_rated": len(paser_rated),
              "osm_roads": len(osm), "osm_rated": len(osm_rated),
              "miles_total": miles(feats), "miles_rated": miles(rated),
              "miles_paser": miles(paser), "miles_paser_rated": miles(paser_rated),
              "miles_osm": miles(osm), "miles_osm_rated": miles(osm_rated),
              "usable_photos": int(len(photos)),
              "usable_photo_dates": [str(photos["captured_at"].min())[:10], str(photos["captured_at"].max())[:10]],
              "images_per_road_max": cap,
              "coord_decimals": coord_decimals,
              "file_mb": round(os.path.getsize(out_path) / 1e6, 2),
              "image_files": len(image_files),
              "images_mb": round(sum(os.path.getsize(p) for p in image_files) / 1e6, 1),
              "listed_photo_dates": [min(dates), max(dates)] if dates else None,
              "bbox": data["bbox"]}
    common.save_json(report, export_dir / "validation.json")
    print(json.dumps(report, indent=1))
    assert report["unique_ids"] and report["invalid"] == 0 and report["outside_detroit_box"] == 0
    assert report["file_mb"] < max_file_mb


if __name__ == "__main__":
    main()
