"""Step 7 of the full-Detroit map: grade every road that has usable photos.

Reads data/detroit_full/manifest.csv and features/part_*.npz (from full_photos.py), the final
model data/models/final/probe.pkl (scaler + logistic probe + Detroit calibration) and the
cutoffs in data/export/cutoffs.json (picked earlier on the calibration roads; not refit here).
No downloads, no API calls.

Usable photo = cheap filter ok AND CLIP filter ok (same rules as the model evaluation).
Per photo: P(good), P(medium), P(bad) = probe on [global, tile mean] features + calibration.
Per road:  mean of its usable photos' probabilities, then the same steps as infer_detroit.py:
  raw = P(good) + 0.5 * P(medium), score = piecewise-linear stretch (cutoffs -> 20/40/60/80),
  condition from the contract's score bands,
  confidence = 1/3 + (top mean probability - 1/3) * min(n_photos, 3) / 3.
Roads with no usable photo are left out here (they are exported unrated).

Writes data/detroit_full/photo_preds.csv and data/detroit_full/road_grades.csv.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/infer_full.py
"""
import sys
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import common
import calibrate
import infer_detroit

sys.path.append(str(Path(__file__).resolve().parent.parent))
import full_common as fc  # noqa: E402


def load_features():
    """image_id -> row in the stacked (n, 1536) feature matrix (the last copy wins)."""
    ids = []
    rows = []
    for path in sorted((fc.full_dir / "features").glob("part_*.npz")):
        part = np.load(path)
        ids.extend(str(i) for i in part["image_id"])
        rows.append(np.concatenate([part["glob"].astype(np.float32), part["tiles"].astype(np.float32)], axis=1))
    feats = np.concatenate(rows)
    where = {}
    for k, image_id in enumerate(ids):
        where[image_id] = k
    return feats, where


def main():
    man = pd.read_csv(fc.full_dir / "manifest.csv", dtype={"image_id": str, "segment_id": str})
    man = man.drop_duplicates("image_id", keep="last")
    ok = man[man["status"] == "ok"].copy()
    ok["quality_ok"] = ok["quality_ok"].astype(str) == "True"
    ok["clip_ok"] = ok["clip_ok"].astype(str) == "True"
    usable = ok[ok["quality_ok"] & ok["clip_ok"]].copy()
    print(f"manifest rows {len(man)}, processed {len(ok)}, usable {len(usable)} "
          f"(cheap filter removed {int((~ok['quality_ok']).sum())}, CLIP removed "
          f"{int((ok['quality_ok'] & ~ok['clip_ok']).sum())})")

    feats, where = load_features()
    idx = [where[i] for i in usable["image_id"]]
    with open(common.models_dir / "final" / "probe.pkl", "rb") as f:
        saved = pickle.load(f)
    assert saved["variant"]["features"] == "both"
    x = saved["scaler"].transform(feats[idx])
    probs = calibrate.apply_calibration(saved["calibration"], saved["model"].predict_proba(x))
    with open(common.data_dir / "export" / "cutoffs.json") as f:
        cutoffs = json.load(f)["cutoffs_on_raw"]

    usable["p_good"] = probs[:, 0]
    usable["p_medium"] = probs[:, 1]
    usable["p_bad"] = probs[:, 2]
    usable["raw"] = infer_detroit.raw_value(probs)
    usable["score"] = infer_detroit.to_score(usable["raw"].values, cutoffs)
    usable["condition"] = infer_detroit.to_condition(usable["score"].values)
    usable["confidence"] = probs.max(axis=1)
    cols = ["image_id", "segment_id", "rank", "captured_at", "is_pano", "crop_kept",
            "p_good", "p_medium", "p_bad", "raw", "score", "condition", "confidence"]
    usable[cols].round(4).to_csv(fc.full_dir / "photo_preds.csv", index=False)

    roads = usable.groupby("segment_id").agg(image_count=("image_id", "size"), p_good=("p_good", "mean"),
                                             p_medium=("p_medium", "mean"), p_bad=("p_bad", "mean"),
                                             newest=("captured_at", "max"), oldest=("captured_at", "min"))
    mean_probs = roads[["p_good", "p_medium", "p_bad"]].values
    roads["raw"] = infer_detroit.raw_value(mean_probs)
    roads["score"] = infer_detroit.to_score(roads["raw"].values, cutoffs)
    roads["condition"] = infer_detroit.to_condition(roads["score"].values)
    roads["top_prob"] = mean_probs.max(axis=1)
    roads["confidence"] = infer_detroit.road_confidence(roads["top_prob"].values, roads["image_count"].values)
    roads.round(4).to_csv(fc.full_dir / "road_grades.csv")
    print(f"rated roads {len(roads)}, photos used {len(usable)}")
    print("conditions:", roads["condition"].value_counts().reindex(infer_detroit.condition_names).to_dict())
    print("photos per rated road:", roads["image_count"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
