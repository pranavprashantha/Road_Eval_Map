"""Final model: the best logistic-probe variant from experiments_probe.py, plus Detroit calibration.

1. Pick the variant (features + training filter + C) with the best NYC + SF out-of-fold photo
   balanced accuracy in data/models/experiments_probe.json (NYC + SF only, no Detroit).
2. Train it on all usable NYC + SF photos that pass the filter.
3. Predict all usable Detroit photos, fit the 12-number calibration on the Detroit 'calib'
   roads (calibrate.py), and evaluate once on the Detroit 'test' roads, before and after.
   Scored with the old Detroit labels and with the fresh-photo rule (PASER 9-10 photos taken
   before the rating day dropped). The saved calibration uses the fresh-photo rule.

Writes data/models/final/: probe.pkl (scaler + model + calibration), detroit_probs.npy,
metrics_final.json, and confusion PNGs in data/models/confusion/final_*.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/final_model.py
"""
import json
import pickle
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import common
import calibrate
import experiments_probe


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    with open(common.models_dir / "experiments_probe.json") as f:
        rows = json.load(f)
    best = None
    for row in rows:
        if best is None or row["photo_bal_acc"] > best["photo_bal_acc"]:
            best = row
    print("picked on NYC + SF CV:", best, flush=True)

    df = common.load_photos()
    train_df = common.train_part(df)
    test_df = common.test_part(df)
    feats = experiments_probe.load_features(best["features"])
    keep = experiments_probe.keep_for_training(train_df, best["train_filter"])
    x_train = feats[train_df.index.values][keep]
    y_train = train_df["y"].values[keep]
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=best["C"], class_weight="balanced", max_iter=3000)
    model.fit(scaler.transform(x_train), y_train)
    probs = model.predict_proba(scaler.transform(feats[test_df.index.values]))

    out_dir = common.models_dir / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "detroit_probs.npy", probs.astype(np.float32))
    rep = calibrated_and_save(test_df, probs, best)

    part = common.detroit_split(test_df)
    calib = (part == "calib") & test_df["fresh_ok"].values
    cal_model = calibrate.fit_calibration(probs[calib], test_df["y"].values[calib])
    with open(out_dir / "probe.pkl", "wb") as f:
        pickle.dump({"variant": best, "scaler": scaler, "model": model, "calibration": cal_model}, f)
    old = rep["old_labels"]
    rep = rep["fresh_labels"]
    print("old labels, calibrated:   " + common.short_line(old["calibrated"]) + f" CI {old['calibrated']['ci95']}")
    print("fresh labels, before:     " + common.short_line(rep["uncalibrated"]) + f" CI {rep['uncalibrated']['ci95']}")
    print("fresh labels, calibrated: " + common.short_line(rep["calibrated"]) + f" CI {rep['calibrated']['ci95']}")
    print("road 3+ calibrated: old", old["calibrated"]["road_3plus"]["balanced_acc"],
          "fresh", rep["calibrated"]["road_3plus"]["balanced_acc"])
    print("test roads / photos: old", old["n_test_roads"], old["n_test_photos"],
          "fresh", rep["n_test_roads"], rep["n_test_photos"])


def calibrated_and_save(test_df, probs, best):
    """Scores with the old Detroit labels and with the fresh-photo rule (labels.py)."""
    rep = {"variant": best,
           "old_labels": calibrate.calibrated_reports(test_df, probs, "final", fresh_only=False),
           "fresh_labels": calibrate.calibrated_reports(test_df, probs, "final", fresh_only=True)}
    common.save_json(rep, common.models_dir / "final" / "metrics_final.json")
    return rep


if __name__ == "__main__":
    main()
