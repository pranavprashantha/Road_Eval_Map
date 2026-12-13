"""Detroit calibration: fix the "everything is medium" shift with a few labeled Detroit roads.

Detroit roads are split once (common.detroit_split): 'calib' = about 25% of roads,
'test' = the other 75%. A tiny correction is fit on the calib photos only:
  vector scaling = multinomial logistic regression on the 3 log-probabilities
  (3 x 3 weights + 3 biases = 12 numbers, class_weight='balanced', C fixed at 1.0, not tuned).
The model itself is not changed. Scores are reported on the 'test' roads only, before and
after calibration, so the two are directly comparable.

Each model is scored twice: with the old Detroit labels and with the fresh-photo rule
(labels.detroit_fresh_photo_ok: PASER 9-10 photos taken before the rating day are dropped).

Writes data/models/metrics_calibrated.json and confusion PNGs (…_detroit_test_calibrated_road.png).

Run:  ~/.venvs/road-eval/bin/python pipeline/model/calibrate.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

import common

# model name -> Detroit probabilities file (rows = common.test_part order)
prediction_files = {
    "probe_lr": "pred_probe_lr_detroit.npy",
    "probe_mlp": "pred_probe_mlp_detroit.npy",
    "finetune_convnext": "finetune_convnext/detroit_probs.npy",
    "finetune_clip_l14": "finetune_clip_l14/detroit_probs.npy",
    "finetune_clip_l14_pano3": "finetune_clip_l14_pano3/detroit_probs.npy",
}


def log_probs(probs):
    return np.log(np.clip(probs, 1e-6, 1.0))


def fit_calibration(calib_probs, calib_y):
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    model.fit(log_probs(calib_probs), calib_y)
    return model


def apply_calibration(model, probs):
    return model.predict_proba(log_probs(probs))


def calibrated_reports(test_df, probs, name, fresh_only=True):
    """Before / after calibration reports on the Detroit test roads, plus confusion PNGs.
    test_df = common.test_part (all usable Detroit photos, same order as probs). The road split
    is always made on all of them, so it is the same with or without fresh_only.
    fresh_only: drop Detroit PASER 9-10 photos taken before the rating day (calib and test)."""
    part = common.detroit_split(test_df)
    keep = np.ones(len(test_df), dtype=bool)
    if fresh_only:
        keep = test_df["fresh_ok"].values
    calib = (part == "calib") & keep
    test = (part == "test") & keep
    cal_model = fit_calibration(probs[calib], test_df["y"].values[calib])
    test_rows = test_df[test]
    before = common.full_report(test_rows, probs[test], with_ci=True)
    after_probs = apply_calibration(cal_model, probs[test])
    after = common.full_report(test_rows, after_probs, with_ci=True)
    conf_dir = common.models_dir / "confusion"
    tag = "" if fresh_only else "_oldlabels"
    common.save_confusion_png(after["photo"]["confusion"], f"{name} Detroit test, calibrated (photo)",
                              conf_dir / f"{name}_detroit_test_calibrated{tag}_photo.png")
    common.save_confusion_png(after["road"]["confusion"], f"{name} Detroit test, calibrated (road)",
                              conf_dir / f"{name}_detroit_test_calibrated{tag}_road.png")
    return {"n_calib_photos": int(calib.sum()), "n_calib_roads": int(test_df[calib]["road"].nunique()),
            "n_test_photos": int(test.sum()), "n_test_roads": int(test_rows["road"].nunique()),
            "uncalibrated": before, "calibrated": after,
            "calibration_weights": np.round(cal_model.coef_, 3).tolist(),
            "calibration_bias": np.round(cal_model.intercept_, 3).tolist()}


def main():
    df = common.load_photos()
    test_df = common.test_part(df)
    out = {}
    for name, file_name in prediction_files.items():
        path = common.models_dir / file_name
        if not path.exists():
            continue
        probs = np.load(path).astype(np.float64)
        old = calibrated_reports(test_df, probs, name, fresh_only=False)
        rep = calibrated_reports(test_df, probs, name, fresh_only=True)
        out[name] = {"old_labels": old, "fresh_labels": rep}
        print(f"{name}")
        print("  old labels,   calibrated: " + common.short_line(old["calibrated"]) + f" CI {old['calibrated']['ci95']}")
        print("  fresh labels, before:     " + common.short_line(rep["uncalibrated"]))
        print("  fresh labels, calibrated: " + common.short_line(rep["calibrated"]) + f" CI {rep['calibrated']['ci95']}")
    common.save_json(out, common.models_dir / "metrics_calibrated.json")


if __name__ == "__main__":
    main()
