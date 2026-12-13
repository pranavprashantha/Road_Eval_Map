"""Shared helpers for the road-condition model: paths, data loading, grouped splits and metrics.

Rules used everywhere (see results.md):
  - Train / validation = NYC + SF only. Detroit is test only (never used to pick anything).
  - Validation splits are by road (segment_id), never by photo, stratified by city + class.
  - Main metric = balanced accuracy. Also macro-F1 and a confusion matrix,
    at photo level and at road level (road = mean of its photos' class probabilities).
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.append(str(Path(__file__).resolve().parent.parent))  # for pipeline/labels.py
import labels  # noqa: E402

project_dir = Path(__file__).resolve().parent.parent.parent
data_dir = project_dir / "data"
photos_dir = data_dir / "photos"
manifest_path = photos_dir / "manifest.csv"
models_dir = data_dir / "models"
sheets_dir = models_dir / "sheets"
log_dir = project_dir / "pipeline" / "logs"
clip_quality_path = models_dir / "clip_quality.csv"

class_names = ["good", "medium", "bad"]
train_cities = ["NYC", "SF"]
test_city = "Detroit"
seed = 42
n_folds = 5


def class_index(names):
    """List of class names -> numpy array of 0 / 1 / 2."""
    out = []
    for name in names:
        out.append(class_names.index(name))
    return np.array(out)


def load_photos(use_clip=True):
    """All photos from manifest.csv with some extra columns:
      road     city + segment_id (segment ids are only unique inside a city)
      y        class index (0 good, 1 medium, 2 bad)
      path_384 the 384 px crop (same image as path_768, smaller)
      clip_ok  CLIP quality check (True if clip_quality.csv is missing or use_clip is False)
      usable   quality_ok and clip_ok
      gap_days days between the photo and its rating date
      fresh_ok False for Detroit PASER 9-10 photos taken before the rating day
               (labels.detroit_fresh_photo_ok; only used when scoring Detroit)
    The row order is the manifest order; feature files use the same order."""
    df = pd.read_csv(manifest_path, dtype={"image_id": str, "segment_id": str})
    df["road"] = df["city"] + "_" + df["segment_id"]
    df["y"] = class_index(df["class"])
    df["path_384"] = df["path_768"].str.replace("_768.jpg", "_384.jpg")
    df["is_pano"] = df["is_pano"].astype(str) == "True"
    df["quality_ok"] = df["quality_ok"].astype(str) == "True"
    df["clip_ok"] = True
    if use_clip and clip_quality_path.exists():
        clip = pd.read_csv(clip_quality_path, dtype={"image_id": str})
        ok = dict(zip(clip["image_id"], clip["clip_ok"].astype(str) == "True"))
        flags = []
        for image_id in df["image_id"]:
            flags.append(ok.get(image_id, True))
        df["clip_ok"] = flags
    df["usable"] = df["quality_ok"] & df["clip_ok"]
    # days between the photo and the rating it got (label freshness)
    captured_day = pd.to_datetime(df["captured_at"]).dt.normalize()
    df["gap_days"] = (captured_day - pd.to_datetime(df["rating_date"])).dt.days.abs()
    # Detroit PASER 9-10: photo must be taken on or after the rating day (labels.py)
    fresh = []
    for city, rating, captured, rating_day in zip(df["city"], df["rating"], df["captured_at"],
                                                  df["rating_date"]):
        if city != test_city:
            fresh.append(True)
        else:
            fresh.append(labels.detroit_fresh_photo_ok(float(rating), captured, rating_day))
    df["fresh_ok"] = fresh
    return df


def train_part(df):
    """Usable NYC + SF photos (train / validation pool)."""
    return df[df["city"].isin(train_cities) & df["usable"]]


def test_part(df):
    """Usable Detroit photos (test only)."""
    return df[(df["city"] == test_city) & df["usable"]]


def detroit_split(test_df):
    """Split usable Detroit photos by road: 'calib' (about 25% of roads, stratified by class)
    and 'test' (the other 75%). Calibration may only be fit on 'calib'; all Detroit scores
    from the calibration step on are reported on 'test' only. Fixed seed, so it never changes.
    Returns a numpy array of 'calib' / 'test' per row of test_df."""
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    part = np.array(["test"] * len(test_df), dtype=object)
    for k, (_, idx) in enumerate(splitter.split(np.zeros(len(test_df)), test_df["class"].values,
                                                test_df["road"].values)):
        if k == 0:
            part[idx] = "calib"
    return part


def make_folds(train_df, n_splits=n_folds, seed_value=seed):
    """Fold number (0..n_splits-1) for each row of train_df. Grouped by road, so all photos of
    a road land in the same fold, and stratified by city + class."""
    strat = (train_df["city"] + "_" + train_df["class"]).values
    groups = train_df["road"].values
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed_value)
    folds = np.zeros(len(train_df), dtype=int)
    for k, (_, val_idx) in enumerate(splitter.split(np.zeros(len(train_df)), strat, groups)):
        folds[val_idx] = k
    return folds


# ---------- metrics ----------

def basic_metrics(y_true, y_pred):
    """Balanced accuracy, macro-F1, plain accuracy and the 3x3 confusion matrix (rows = true)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return {"n": 0}
    return {
        "n": int(len(y_true)),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2],
                                         zero_division=0)), 4),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def good_bad_auc(y, probs):
    """Threshold-free check: AUC of the score P(bad) - P(good) for telling good from bad
    (medium left out). 0.5 = no ranking signal. Useful when a model puts every photo in one
    class (shifted scores) but still ranks them in the right order."""
    y = np.asarray(y)
    probs = np.asarray(probs)
    keep = y != 1
    if keep.sum() == 0 or len(np.unique(y[keep])) < 2:
        return None
    score = probs[keep, 2] - probs[keep, 0]
    return round(float(roc_auc_score(y[keep] == 2, score)), 4)


def road_table(df, probs):
    """One row per road: true class, number of photos, mean probabilities, predicted class
    (argmax of the mean probabilities) and pano share."""
    p = pd.DataFrame(probs, columns=["p0", "p1", "p2"], index=df.index)
    p["road"] = df["road"].values
    p["y"] = df["y"].values
    p["city"] = df["city"].values
    p["is_pano"] = df["is_pano"].values
    roads = p.groupby("road").agg(y=("y", "first"), city=("city", "first"), n=("y", "size"),
                                  pano_share=("is_pano", "mean"),
                                  p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    roads["pred"] = roads[["p0", "p1", "p2"]].values.argmax(axis=1)
    return roads


def bootstrap_road_ci(df, probs, n_boot=1000, seed_value=seed):
    """95% CI for balanced accuracy by resampling roads with replacement.
    Returns {photo: [low, high], road: [low, high]} (photo level = all photos of the drawn roads)."""
    rng = np.random.default_rng(seed_value)
    pred = probs.argmax(axis=1)
    y = df["y"].values
    roads = df["road"].values
    road_ids = np.unique(roads)
    rows_of = {}
    for i, r in enumerate(roads):
        rows_of.setdefault(r, []).append(i)
    rt = road_table(df, probs)
    road_y = rt.loc[road_ids, "y"].values
    road_pred = rt.loc[road_ids, "pred"].values
    photo_scores = []
    road_scores = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(road_ids), len(road_ids))
        idx = []
        for k in pick:
            idx.extend(rows_of[road_ids[k]])
        photo_scores.append(balanced_accuracy_score(y[idx], pred[idx]))
        road_scores.append(balanced_accuracy_score(road_y[pick], road_pred[pick]))
    return {"photo": [round(float(np.percentile(photo_scores, 2.5)), 4),
                      round(float(np.percentile(photo_scores, 97.5)), 4)],
            "road": [round(float(np.percentile(road_scores, 2.5)), 4),
                     round(float(np.percentile(road_scores, 97.5)), 4)]}


def full_report(df, probs, with_ci=False):
    """Photo + road level metrics, overall and broken down by city and by pano / flat.
    df: the evaluated photos (needs road, y, city, is_pano). probs: (n, 3) class probabilities."""
    probs = np.asarray(probs)
    pred = probs.argmax(axis=1)
    y = df["y"].values
    rep = {"photo": basic_metrics(y, pred)}
    roads = road_table(df, probs)
    rep["road"] = basic_metrics(roads["y"], roads["pred"])
    big = roads[roads["n"] >= 3]
    rep["road_3plus"] = basic_metrics(big["y"], big["pred"])
    rep["photo"]["good_bad_auc"] = good_bad_auc(y, probs)
    rep["road"]["good_bad_auc"] = good_bad_auc(roads["y"], roads[["p0", "p1", "p2"]].values)
    rep["by_city"] = {}
    for city in sorted(df["city"].unique()):
        mask = (df["city"] == city).values
        rc = roads[roads["city"] == city]
        rep["by_city"][city] = {"photo": basic_metrics(y[mask], pred[mask]),
                                "road": basic_metrics(rc["y"], rc["pred"])}
    rep["by_type"] = {}
    for name, flag in [("pano", True), ("flat", False)]:
        mask = (df["is_pano"] == flag).values
        rep["by_type"][name] = {"photo": basic_metrics(y[mask], pred[mask])}
    if with_ci:
        rep["ci95"] = bootstrap_road_ci(df, probs)
    return rep


def baseline_reports(train_df, eval_df, seed_value=seed):
    """Two dumb baselines on eval_df: always the training majority class, and random guesses
    drawn from the training class prior (fixed seed)."""
    counts = np.bincount(train_df["y"].values, minlength=3)
    prior = counts / counts.sum()
    majority = np.zeros((len(eval_df), 3))
    majority[:, int(counts.argmax())] = 1.0
    rng = np.random.default_rng(seed_value)
    draws = rng.choice(3, size=len(eval_df), p=prior)
    prior_probs = np.zeros((len(eval_df), 3))
    prior_probs[np.arange(len(eval_df)), draws] = 1.0
    return {"majority": full_report(eval_df, majority),
            "prior": full_report(eval_df, prior_probs),
            "train_prior": [round(float(v), 4) for v in prior]}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_confusion_png(confusion, title, path):
    """Small confusion matrix picture (rows = true class, columns = predicted), row-normalised colours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(confusion, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    share = cm / row_sums
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=100)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            color = "white" if share[i, j] > 0.6 else "black"
            ax.text(j, i, f"{int(cm[i, j])}\n{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def short_line(rep):
    """One-line summary: photo / road balanced accuracy and macro-F1."""
    return (f"photo bal_acc {rep['photo']['balanced_acc']:.3f} f1 {rep['photo']['macro_f1']:.3f} | "
            f"road bal_acc {rep['road']['balanced_acc']:.3f} f1 {rep['road']['macro_f1']:.3f} "
            f"(n_roads {rep['road']['n']})")
