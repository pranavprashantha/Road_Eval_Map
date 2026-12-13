"""Compare label clean-up and feature options with the logistic probe (NYC + SF only, no Detroit).

Training filters (applied to the training folds only):
  all        every usable photo
  gap183     only photos within 183 days of their rating
  gap90      only photos within 90 days of their rating
  sf_only    drop NYC from training (NYC labels look the noisiest)
Features:
  global     one 224 px squashed view (features_vitl14.npy)
  tiles      mean of the 6 full-resolution road tiles (features_vitl14_tiles.npy)
  both       global and tile-mean side by side (1536 numbers)

Every variant is scored on the SAME validation photos: out-of-fold over all usable NYC + SF
photos (5 grouped folds), so a cleaner training set does not get an easier test.
C is picked per variant from the same grid as train_probe.py.

Writes data/models/experiments_probe.json and prints a table.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/experiments_probe.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score

import common
import train_probe

train_filters = ["all", "gap183", "gap90", "sf_only"]


def keep_for_training(train_df, name):
    if name == "all":
        return np.ones(len(train_df), dtype=bool)
    if name == "gap183":
        return (train_df["gap_days"] <= 183).values
    if name == "gap90":
        return (train_df["gap_days"] <= 90).values
    if name == "sf_only":
        return (train_df["city"] == "SF").values
    raise ValueError(name)


def load_features(name):
    glob = np.load(common.models_dir / "features_vitl14.npy")
    if name == "global":
        return glob
    tiles_path = common.models_dir / "features_vitl14_tiles.npy"
    if not tiles_path.exists():
        return None
    tiles = np.load(tiles_path).astype(np.float32).mean(axis=1)
    if name == "tiles":
        return tiles
    return np.concatenate([glob, tiles], axis=1)


def oof_probs(x, y, folds, keep, c_value):
    oof = np.zeros((len(y), 3))
    for k in range(common.n_folds):
        tr = (folds != k) & keep
        va = folds == k
        oof[va] = train_probe.fit_predict("lr", c_value, x[tr], y[tr], x[va])
    return oof


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    df = common.load_photos()
    train_df = common.train_part(df)
    folds = common.make_folds(train_df)
    y = train_df["y"].values
    is_sf = (train_df["city"] == "SF").values
    rows = []
    for feat_name in ["global", "tiles", "both"]:
        feats = load_features(feat_name)
        if feats is None:
            print(f"{feat_name}: features not ready, skipped")
            continue
        x = feats[train_df.index.values]
        for filt in train_filters:
            keep = keep_for_training(train_df, filt)
            best = None
            for c_value in train_probe.lr_grid:
                oof = oof_probs(x, y, folds, keep, c_value)
                fold_scores = []
                for k in range(common.n_folds):
                    va = folds == k
                    fold_scores.append(balanced_accuracy_score(y[va], oof[va].argmax(axis=1)))
                if best is None or np.mean(fold_scores) > best[0]:
                    best = (np.mean(fold_scores), c_value, oof)
            score, c_value, oof = best
            rep = common.full_report(train_df, oof)
            row = {"features": feat_name, "train_filter": filt, "C": c_value,
                   "n_train_photos": int(keep.sum()),
                   "photo_bal_acc": rep["photo"]["balanced_acc"],
                   "road_bal_acc": rep["road"]["balanced_acc"],
                   "photo_good_bad_auc": rep["photo"]["good_bad_auc"],
                   "SF_photo": rep["by_city"]["SF"]["photo"]["balanced_acc"],
                   "NYC_photo": rep["by_city"]["NYC"]["photo"]["balanced_acc"],
                   "pano_photo": rep["by_type"]["pano"]["photo"]["balanced_acc"],
                   "flat_photo": rep["by_type"]["flat"]["photo"]["balanced_acc"]}
            rows.append(row)
            print(row, flush=True)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    common.save_json(rows, common.models_dir / "experiments_probe.json")


if __name__ == "__main__":
    main()
