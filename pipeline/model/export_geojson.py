"""Export Detroit road grades for the StreetGrade map (BACKEND_CONTRACT.md).

Needs infer_detroit.py to have run. Reads only local files (no downloads, no API calls).

Roads: every Detroit PASER section in data/detroit/paser_detroit.geojson (clipped to the city).
  A MultiLineString is split into LineStrings <id>-0, <id>-1, ... (they share the grade).
  Rated = sections in data/export/detroit_road_grades.csv; all others go out unrated
  (condition / score / confidence null, image_count 0, images []).
  The true PASER rating is NOT written to the geojson.

Field mapping:
  segment_id  "det_<objectid>" (objectid = the SEMCOG PASER section id), "-<k>" for multi parts
  road_name   strname (null if empty)
  highway     from SEMCOG NFC (US functional class) -> OSM highway type:
              1 Interstate -> motorway, 2 Other freeway/expressway -> trunk,
              3 Other principal arterial -> primary, 4 Minor arterial -> secondary,
              5 Major collector -> tertiary, 6 Minor collector -> unclassified,
              7 Local -> residential, other -> road
  length_m    geodesic length of the line (haversine), 1 decimal
  osm_way_id  null (PASER sections are not OSM ways); osm_smoothness null
  images      up to 8 photos per road (most recent first), url /images/<image_id>.jpg

Writes data/export/road_segments.geojson, data/export/images/, data/export/eval_by_condition.csv
and data/export/README.md, then validates the file.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/export_geojson.py
"""
import os
import json
import math
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import common
import infer_detroit

export_dir = infer_detroit.export_dir
image_dir = export_dir / "images"
paser_path = common.data_dir / "detroit" / "paser_detroit.geojson"
max_images = 8
nfc_to_highway = {1: "motorway", 2: "trunk", 3: "primary", 4: "secondary", 5: "tertiary",
                  6: "unclassified", 7: "residential"}
model_version = "detroit-v1: CLIP ViT-L/14 (global + 6 road tiles) logistic probe, SF-trained, Detroit-calibrated"
detroit_box = (-83.32, 42.24, -82.89, 42.46)  # city boundary bbox plus a small margin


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


def clean_coords(coords):
    """Round to 6 decimals and drop repeated points."""
    out = []
    for c in coords:
        p = [round(float(c[0]), 6), round(float(c[1]), 6)]
        if not out or p != out[-1]:
            out.append(p)
    return out


def r2(x):
    return None if x is None else round(float(x), 2)


def build_images(photos):
    """images[] for one road: up to max_images, most recent first. Copies the 384 px crops."""
    photos = photos.sort_values("captured_at", ascending=False).head(max_images)
    out = []
    for _, p in photos.iterrows():
        name = f"{p['image_id']}.jpg"
        target = image_dir / name
        if not target.exists():
            shutil.copyfile(common.project_dir / p["path_384"], target)
        out.append({"url": f"/images/{name}", "condition": p["condition"],
                    "confidence": r2(p["confidence"]),
                    "captured_at": str(p["captured_at"])[:10]})
    return out


def is_valid(feature):
    """The UI's rules: LineString with 2+ points, string segment_id, condition in the 5 classes or null."""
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
    image_dir.mkdir(parents=True, exist_ok=True)
    grades = pd.read_csv(export_dir / "detroit_road_grades.csv", dtype={"segment_id": str})
    grades = grades.set_index("segment_id")
    photos = pd.read_csv(export_dir / "detroit_photo_preds.csv", dtype={"image_id": str, "segment_id": str})
    photos_by_road = dict(list(photos.groupby("segment_id")))
    with open(paser_path) as f:
        paser = json.load(f)

    features = []
    for f in paser["features"]:
        props = f["properties"]
        geom = f["geometry"]
        if geom is None:
            continue
        sid = str(props["objectid"])
        if geom["type"] == "LineString":
            parts = [(f"det_{sid}", geom["coordinates"])]
        else:
            parts = []
            for k, part in enumerate(geom["coordinates"]):
                parts.append((f"det_{sid}-{k}", part))
        rated = sid in grades.index
        images = []
        if rated:
            g = grades.loc[sid]
            images = build_images(photos_by_road[sid])
        name = props.get("strname")
        if not isinstance(name, str) or not name.strip():
            name = None
        for seg_id, coords in parts:
            coords = clean_coords(coords)
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "segment_id": seg_id,
                    "osm_way_id": None,
                    "road_name": name,
                    "highway": nfc_to_highway.get(props.get("nfc"), "road"),
                    "length_m": round(line_length(coords), 1),
                    "condition": g["condition"] if rated else None,
                    "score": int(round(g["score"])) if rated else None,
                    "confidence": r2(g["confidence"]) if rated else None,
                    "image_count": int(g["image_count"]) if rated else 0,
                    "images": images,
                    "osm_smoothness": None,
                },
            })

    xs = [c[0] for feat in features for c in feat["geometry"]["coordinates"]]
    ys = [c[1] for feat in features for c in feat["geometry"]["coordinates"]]
    bbox = [round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6)]
    rated_count = sum(1 for feat in features if feat["properties"]["condition"] is not None)
    collection = {
        "type": "FeatureCollection",
        "bbox": bbox,
        "metadata": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_version": model_version,
            "region": "Detroit, MI",
            "bbox": bbox,
            "segment_count": len(features),
            "rated_count": rated_count,
            "sample": False,
            "note": "Conditions are model ESTIMATES from street photos, not official ratings. "
                    "Photos: Mapillary contributors, CC BY-SA 4.0.",
        },
        "features": features,
    }
    out_path = export_dir / "road_segments.geojson"
    with open(out_path, "w") as f:
        json.dump(collection, f, separators=(",", ":"))

    write_eval(grades)
    validate(out_path)


def write_eval(grades):
    """Rated labeled roads: map prediction vs true PASER. Includes the split flag; the
    trustworthy numbers are split == 'test' (calibration roads were used to fit the calibration
    and the cutoffs)."""
    df = common.load_photos()
    det = common.test_part(df).copy()
    det["part"] = common.detroit_split(det)
    truth = det.groupby("segment_id").agg(split=("part", "first"), true_paser=("rating", "first"),
                                          fresh_label_ok=("fresh_ok", "any"))
    ev = grades.join(truth, how="inner")
    ev["true_condition"] = [infer_detroit.condition_names[infer_detroit.paser_band(float(p))]
                            for p in ev["true_paser"]]
    ev["true_class3"] = [("bad" if p <= 4 else "medium" if p <= 7 else "good") for p in ev["true_paser"]]
    cols = ["split", "fresh_label_ok", "true_paser", "true_condition", "true_class3", "condition",
            "score", "confidence", "image_count", "p_good", "p_medium", "p_bad"]
    ev[cols].round(4).to_csv(export_dir / "eval_by_condition.csv", index_label="segment_id")

    names = infer_detroit.condition_names
    test = ev[(ev["split"] == "test") & ev["fresh_label_ok"]]
    lines = ["| map colour (predicted) | test roads | exact PASER band | within one class | "
             "truly bad (PASER 1-4) | truly medium (5-7) | truly good (8-10) | mean true PASER |",
             "|---|---|---|---|---|---|---|---|"]
    for k, name in enumerate(names):
        s = test[test["condition"] == name]
        if len(s) == 0:
            lines.append(f"| {name} | 0 | - | - | - | - | - | - |")
            continue
        true_k = np.array([names.index(c) for c in s["true_condition"]])
        lines.append(
            f"| {name} | {len(s)} | {100 * (true_k == k).mean():.0f}% | {100 * (abs(true_k - k) <= 1).mean():.0f}% "
            f"| {100 * (s['true_class3'] == 'bad').mean():.0f}% | {100 * (s['true_class3'] == 'medium').mean():.0f}% "
            f"| {100 * (s['true_class3'] == 'good').mean():.0f}% | {s['true_paser'].mean():.1f} |")
    pred_k = np.array([names.index(c) for c in test["condition"]])
    true_k = np.array([names.index(c) for c in test["true_condition"]])
    summary = {"n_test_roads": len(test), "exact": round(float((pred_k == true_k).mean()), 3),
               "within_one": round(float((abs(pred_k - true_k) <= 1).mean()), 3)}
    from sklearn.metrics import balanced_accuracy_score
    pred3 = [("bad" if c in ("critical", "poor") else "medium" if c == "fair" else "good") for c in test["condition"]]
    summary["three_class_bal_acc"] = round(float(balanced_accuracy_score(test["true_class3"], pred3)), 3)
    with open(export_dir / "eval_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    common.save_json(summary, export_dir / "eval_summary.json")
    print("\n".join(lines))
    print(summary)


def validate(path):
    with open(path) as f:
        data = json.load(f)
    feats = data["features"]
    ids = [ft["properties"]["segment_id"] for ft in feats]
    bad = [ft for ft in feats if not is_valid(ft)]
    out_of_box = 0
    for ft in feats:
        for lon, lat in ft["geometry"]["coordinates"]:
            if not (detroit_box[0] <= lon <= detroit_box[2] and detroit_box[1] <= lat <= detroit_box[3]):
                out_of_box += 1
                break
    rated = [ft for ft in feats if ft["properties"]["condition"] is not None]
    unrated = [ft for ft in feats if ft["properties"]["condition"] is None]
    for ft in unrated:
        p = ft["properties"]
        assert p["score"] is None and p["confidence"] is None and p["image_count"] == 0 and p["images"] == []
    for ft in rated:
        p = ft["properties"]
        assert 0 <= p["score"] <= 100 and 0 <= p["confidence"] <= 1 and p["image_count"] >= 1
        assert len(p["images"]) >= 1
        for im in p["images"]:
            assert (export_dir / im["url"].lstrip("/")).exists(), im["url"]
    per_condition = {}
    for name in infer_detroit.condition_names:
        per_condition[name] = sum(1 for ft in rated if ft["properties"]["condition"] == name)
    miles_total = sum(ft["properties"]["length_m"] for ft in feats) / 1609.344
    miles_rated = sum(ft["properties"]["length_m"] for ft in rated) / 1609.344
    image_files = list(image_dir.glob("*.jpg"))
    image_mb = sum(os.path.getsize(p) for p in image_files) / 1e6
    report = {"features": len(feats), "unique_ids": len(set(ids)) == len(ids), "invalid": len(bad),
              "outside_detroit_box": out_of_box, "rated": len(rated), "unrated": len(unrated),
              "per_condition": per_condition, "miles_total": round(miles_total, 1),
              "miles_rated": round(miles_rated, 1),
              "file_mb": round(os.path.getsize(path) / 1e6, 2),
              "image_files": len(image_files), "images_mb": round(image_mb, 1),
              "bbox": data["bbox"]}
    common.save_json(report, export_dir / "validation.json")
    print(json.dumps(report, indent=1))
    assert report["unique_ids"] and report["invalid"] == 0 and report["outside_detroit_box"] == 0


if __name__ == "__main__":
    main()
