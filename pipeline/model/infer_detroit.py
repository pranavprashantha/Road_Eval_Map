"""Grade every Detroit road we already have photos for, with the final model.

Uses only cached features (features.py + features_tiles.py) and data/models/final/probe.pkl.
No downloads, no API calls.

Photos used for the map: all Detroit photos that pass the cheap filter and the CLIP filter.
The fresh-photo rule (labels.detroit_fresh_photo_ok) is NOT used for the map, because it
needs the true PASER rating, which the map must not know. It is only used to pick clean
labels when fitting the cutoffs below (calibration roads only).

Per photo: P(good), P(medium), P(bad) from the probe + its Detroit calibration.
Per road:  mean of its photos' probabilities.

raw = P(good) + 0.5 * P(medium)     (0 = surely bad, 1 = surely good)

5 map classes, lined up with PASER:
  critical = PASER 1-2, poor = 3-4  (model class "bad")
  fair     = PASER 5-7              (model class "medium")
  good     = PASER 8, excellent = 9-10  (model class "good")
Cutoffs on `raw` are chosen on the 178 CALIBRATION roads only (fresh labels): quantile
matching, so each class gets the same share of calibration roads as its PASER band has.
Then raw is stretched piecewise-linearly so the cutoffs land on 20 / 40 / 60 / 80, which are
the fixed score bands of BACKEND_CONTRACT.md (score >= 80 excellent, 60-79 good, ...).

Road confidence = chance (1/3) + (top mean probability - 1/3) * min(n_photos, 3) / 3
  (roads with 1-2 photos are pulled toward chance; 3+ photos keep the plain top probability).
Photo confidence = that photo's top probability.

Writes:
  data/export/detroit_photo_preds.csv  one row per usable Detroit photo
  data/export/detroit_road_grades.csv  one row per rated road (no true labels)
  data/export/cutoffs.json             the cutoffs and how they were picked

Run:  ~/.venvs/road-eval/bin/python pipeline/model/infer_detroit.py
"""
import json
import pickle

import numpy as np
import pandas as pd

import common
import calibrate
import experiments_probe

export_dir = common.data_dir / "export"
condition_names = ["critical", "poor", "fair", "good", "excellent"]  # low to high score
score_knots = [20, 40, 60, 80]


def paser_band(paser):
    """True PASER -> index into condition_names."""
    if paser <= 2:
        return 0
    if paser <= 4:
        return 1
    if paser <= 7:
        return 2
    if paser <= 8:
        return 3
    return 4


def raw_value(probs):
    """P(good) + 0.5 * P(medium). probs columns: good, medium, bad."""
    probs = np.asarray(probs)
    return probs[:, 0] + 0.5 * probs[:, 1]


def pick_cutoffs(calib_raw, calib_band):
    """Quantile matching: sort calibration roads by raw; the lowest share_0 of them are
    'critical', the next share_1 'poor', ... with share_k = share of calibration roads whose
    true PASER band is k. Each cutoff is the midpoint between the two neighbouring roads."""
    order = np.sort(calib_raw)
    counts = np.bincount(calib_band, minlength=5)
    cutoffs = []
    position = 0
    for k in range(4):
        position += counts[k]
        if position <= 0:
            cutoffs.append(float(order[0]))
        elif position >= len(order):
            cutoffs.append(float(order[-1]))
        else:
            cutoffs.append(float((order[position - 1] + order[position]) / 2))
    return cutoffs, counts.tolist()


def to_score(raw, cutoffs):
    """Piecewise-linear stretch: 0 -> 0, cutoffs -> 20/40/60/80, 1 -> 100."""
    xs = [0.0] + list(cutoffs) + [1.0]
    ys = [0.0] + score_knots + [100.0]
    return np.interp(raw, xs, ys)


def to_condition(score):
    """Contract bands: 80-100 excellent, 60-79 good, 40-59 fair, 20-39 poor, 0-19 critical."""
    out = []
    for s in score:
        if s >= 80:
            out.append("excellent")
        elif s >= 60:
            out.append("good")
        elif s >= 40:
            out.append("fair")
        elif s >= 20:
            out.append("poor")
        else:
            out.append("critical")
    return out


def road_confidence(top_prob, n_photos):
    weight = np.minimum(np.asarray(n_photos), 3) / 3.0
    return 1.0 / 3.0 + (np.asarray(top_prob) - 1.0 / 3.0) * weight


def main():
    export_dir.mkdir(parents=True, exist_ok=True)
    df = common.load_photos()
    det = common.test_part(df).copy()  # all usable Detroit photos (quality + CLIP filter)
    det["part"] = common.detroit_split(det)

    with open(common.models_dir / "final" / "probe.pkl", "rb") as f:
        saved = pickle.load(f)
    feats = experiments_probe.load_features(saved["variant"]["features"])
    x = saved["scaler"].transform(feats[det.index.values])
    probs = calibrate.apply_calibration(saved["calibration"], saved["model"].predict_proba(x))
    det["p_good"] = probs[:, 0]
    det["p_medium"] = probs[:, 1]
    det["p_bad"] = probs[:, 2]

    # ---- cutoffs: calibration roads only, fresh photos and fresh labels ----
    cal = det[(det["part"] == "calib") & det["fresh_ok"]]
    cal_roads = cal.groupby("road").agg(p0=("p_good", "mean"), p1=("p_medium", "mean"),
                                        p2=("p_bad", "mean"), paser=("rating", "first"))
    cal_raw = raw_value(cal_roads[["p0", "p1", "p2"]].values)
    cal_band = np.array([paser_band(float(p)) for p in cal_roads["paser"]])
    cutoffs, band_counts = pick_cutoffs(cal_raw, cal_band)
    assert all(cutoffs[i] < cutoffs[i + 1] for i in range(3)), cutoffs
    cal_pred = np.array([condition_names.index(c) for c in to_condition(to_score(cal_raw, cutoffs))])
    print("cutoffs on raw:", [round(c, 4) for c in cutoffs], "calib band counts", band_counts)
    print("calibration roads: 5-class exact", round(float((cal_pred == cal_band).mean()), 3),
          "within one class", round(float((abs(cal_pred - cal_band) <= 1).mean()), 3))

    # ---- per photo ----
    det["raw"] = raw_value(probs)
    det["score"] = to_score(det["raw"].values, cutoffs)
    det["condition"] = to_condition(det["score"].values)
    det["confidence"] = probs.max(axis=1)
    photo_cols = ["image_id", "segment_id", "road", "part", "captured_at", "path_384", "fresh_ok",
                  "p_good", "p_medium", "p_bad", "raw", "score", "condition", "confidence"]
    det[photo_cols].round(4).to_csv(export_dir / "detroit_photo_preds.csv", index=False)

    # ---- per road ----
    roads = det.groupby("segment_id").agg(image_count=("image_id", "size"), p_good=("p_good", "mean"),
                                          p_medium=("p_medium", "mean"), p_bad=("p_bad", "mean"),
                                          part=("part", "first"))
    mean_probs = roads[["p_good", "p_medium", "p_bad"]].values
    roads["raw"] = raw_value(mean_probs)
    roads["score"] = to_score(roads["raw"].values, cutoffs)
    roads["condition"] = to_condition(roads["score"].values)
    roads["top_prob"] = mean_probs.max(axis=1)
    roads["confidence"] = road_confidence(roads["top_prob"].values, roads["image_count"].values)
    roads.round(4).to_csv(export_dir / "detroit_road_grades.csv")
    print(f"rated roads: {len(roads)}, photos: {len(det)}")
    print("conditions:", roads["condition"].value_counts().reindex(condition_names).to_dict())

    common.save_json({
        "raw": "P(good) + 0.5 * P(medium), road = mean over its photos",
        "cutoffs_on_raw": [round(c, 5) for c in cutoffs],
        "score_knots": score_knots,
        "classes_low_to_high": condition_names,
        "paser_bands": {"critical": "1-2", "poor": "3-4", "fair": "5-7", "good": "8", "excellent": "9-10"},
        "picked_on": f"{len(cal_roads)} Detroit calibration roads (fresh labels), quantile matching",
        "calibration_band_counts": band_counts,
        "road_confidence": "1/3 + (max mean prob - 1/3) * min(n_photos, 3) / 3",
    }, export_dir / "cutoffs.json")


if __name__ == "__main__":
    main()
