"""Accuracy numbers for data/export/README.md, on the Detroit TEST roads (clean labels) only.

1. Confidence bands: does the map's confidence say which grades to trust?
   Uses eval_by_condition.csv (grades from the labeled photos; check_full_path.py showed the
   full-city code gives the same grades for all 511 test roads). Confidence is the map's own
   formula: 1/3 + (top mean probability - 1/3) * min(n_photos, 3) / 3.
   The map shows it as a whole percent, so the bands are on that: under 45%, 45-54%, 55% and up.
   "Right" = the 3-class grade (bad = critical/poor, medium = fair, good = good/excellent)
   matches the true PASER class (1-4 / 5-7 / 8-10).
2. The full-city map itself (road_grades.csv, new 2023+ photos) on the same test roads, vs true
   PASER. The PASER ratings are older than many of these photos, so this is a rough check.

Writes data/export/eval_confidence.json.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/eval_confidence.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

import common
import infer_detroit

sys.path.append(str(Path(__file__).resolve().parent.parent))
import full_common as fc  # noqa: E402

export_dir = common.data_dir / "export"
three_class = {"critical": "bad", "poor": "bad", "fair": "medium", "good": "good", "excellent": "good"}
bands = [("under 45%", 0, 45), ("45-54%", 45, 55), ("55% and up", 55, 101)]


def scores(pred, true):
    """pred / true: lists of 5-class names. Returns exact, within one, 3-class right, 3-class bal acc."""
    names = infer_detroit.condition_names
    p = np.array([names.index(c) for c in pred])
    t = np.array([names.index(c) for c in true])
    p3 = [three_class[c] for c in pred]
    t3 = [three_class[c] for c in true]
    return {"roads": len(p),
            "exact": round(float((p == t).mean()), 3),
            "within_one": round(float((np.abs(p - t) <= 1).mean()), 3),
            "three_class_right": round(float(np.mean([a == b for a, b in zip(p3, t3)])), 3),
            "three_class_bal_acc": round(float(balanced_accuracy_score(t3, p3)), 3)}


def main():
    ev = pd.read_csv(export_dir / "eval_by_condition.csv", dtype={"segment_id": str})
    test = ev[(ev["split"] == "test") & ev["fresh_label_ok"]].copy()

    # 1. confidence bands
    test["right3"] = [three_class[p] == three_class[t] for p, t in zip(test["condition"], test["true_condition"])]
    shown = np.round(test["confidence"].values * 100)
    band_rows = []
    for name, lo, hi in bands:
        part = test[(shown >= lo) & (shown < hi)]
        row = {"band": name, "roads": len(part), "three_class_right": round(float(part["right3"].mean()), 3)}
        row.update({k: v for k, v in scores(list(part["condition"]), list(part["true_condition"])).items()
                    if k in ("exact", "within_one")})
        band_rows.append(row)
    auc = roc_auc_score(test["right3"], test["confidence"])

    # 2. full-city map grades on the same test roads
    grades = pd.read_csv(fc.full_dir / "road_grades.csv", dtype={"segment_id": str}).set_index("segment_id")
    pairs = []
    for sid, true_c in zip(test["segment_id"], test["true_condition"]):
        key = "det_" + sid
        if key in grades.index:
            pairs.append((key, grades.loc[key, "condition"], true_c))
    full = scores([p[1] for p in pairs], [p[2] for p in pairs])
    by_label = dict(zip("det_" + test["segment_id"], test["condition"]))
    full["same_condition_as_labeled_photo_grade"] = round(float(np.mean([by_label[k] == c for k, c, _ in pairs])), 3)
    full["test_roads_without_full_city_grade"] = int(len(test) - len(pairs))

    report = {"test_roads": len(test),
              "labeled_photo_grades": scores(list(test["condition"]), list(test["true_condition"])),
              "confidence_bands": band_rows,
              "confidence_auc_three_class_right": round(float(auc), 3),
              "full_city_map_on_test_roads": full}
    common.save_json(report, export_dir / "eval_confidence.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
