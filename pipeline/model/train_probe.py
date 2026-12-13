"""Step 2: frozen-feature baselines on the ViT-L/14 embeddings (features.py).

  - logistic regression (class_weight='balanced'), C tuned on 5-fold grouped CV
  - small MLP (one hidden layer, balanced sample weights), alpha tuned the same way
Both trained on usable NYC + SF photos only. Hyperparameters picked by the mean photo-level
balanced accuracy over the 5 grouped folds (folds split by road). The picked setting is then
refit on all NYC + SF and evaluated once on Detroit.

Writes data/models/metrics_baselines.json, metrics_probe_lr.json, metrics_probe_mlp.json,
confusion PNGs in data/models/confusion/, and the predictions as .npy.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/train_probe.py
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning

import common

lr_grid = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
mlp_grid = [0.1, 1.0, 3.0, 10.0]  # L2 alpha
mlp_hidden = 256


def balanced_weights(y):
    """Per-sample weights so every class has the same total weight."""
    counts = np.bincount(y, minlength=3)
    w = np.zeros(len(y))
    for k in range(3):
        w[y == k] = len(y) / (3.0 * counts[k])
    return w


def make_model(kind, value):
    if kind == "lr":
        return LogisticRegression(C=value, class_weight="balanced", max_iter=3000)
    return MLPClassifier(hidden_layer_sizes=(mlp_hidden,), alpha=value, max_iter=300,
                         random_state=common.seed)


def fit_predict(kind, value, x_train, y_train, x_eval):
    scaler = StandardScaler().fit(x_train)
    model = make_model(kind, value)
    if kind == "lr":
        model.fit(scaler.transform(x_train), y_train)
    else:
        model.fit(scaler.transform(x_train), y_train, sample_weight=balanced_weights(y_train))
    return model.predict_proba(scaler.transform(x_eval))


def cross_validate(kind, value, x, y, folds):
    """Out-of-fold probabilities and the per-fold photo balanced accuracy."""
    oof = np.zeros((len(y), 3))
    scores = []
    for k in range(common.n_folds):
        tr = folds != k
        va = folds == k
        oof[va] = fit_predict(kind, value, x[tr], y[tr], x[va])
        scores.append(balanced_accuracy_score(y[va], oof[va].argmax(axis=1)))
    return oof, scores


def run(kind, grid, x_train, y_train, folds, train_df, x_test, test_df):
    t0 = time.time()
    rows = []
    best = None
    for value in grid:
        oof, scores = cross_validate(kind, value, x_train, y_train, folds)
        road = common.full_report(train_df, oof)["road"]["balanced_acc"]
        rows.append({"value": value, "fold_photo_bal_acc": [round(s, 4) for s in scores],
                     "mean_photo_bal_acc": round(float(np.mean(scores)), 4),
                     "oof_road_bal_acc": road})
        print(f"  {kind} {value}: photo {np.mean(scores):.4f} (+-{np.std(scores):.4f}) road {road:.4f}",
              flush=True)
        if best is None or np.mean(scores) > best[0]:
            best = (np.mean(scores), value, oof)
    _, value, oof = best
    print(f"  picked {value}", flush=True)
    val_report = common.full_report(train_df, oof)
    fold0 = folds == 0
    fold0_report = common.full_report(train_df[fold0], oof[fold0])
    # final model on all NYC + SF, one Detroit evaluation
    test_probs = fit_predict(kind, value, x_train, y_train, x_test)
    test_report = common.full_report(test_df, test_probs, with_ci=True)
    name = "probe_" + kind
    np.save(common.models_dir / f"pred_{name}_val_oof.npy", oof.astype(np.float32))
    np.save(common.models_dir / f"pred_{name}_detroit.npy", test_probs.astype(np.float32))
    out = {"model": name, "features": "open_clip ViT-L-14 openai, 224 squash",
           "grid": rows, "picked": value, "val_oof": val_report, "val_fold0": fold0_report,
           "detroit": test_report, "seconds": round(time.time() - t0)}
    common.save_json(out, common.models_dir / f"metrics_{name}.json")
    conf_dir = common.models_dir / "confusion"
    common.save_confusion_png(val_report["photo"]["confusion"], f"{name} NYC+SF val (photo)",
                              conf_dir / f"{name}_val_photo.png")
    common.save_confusion_png(test_report["photo"]["confusion"], f"{name} Detroit (photo)",
                              conf_dir / f"{name}_detroit_photo.png")
    common.save_confusion_png(test_report["road"]["confusion"], f"{name} Detroit (road)",
                              conf_dir / f"{name}_detroit_road.png")
    print(f"{name} val:     " + common.short_line(val_report))
    print(f"{name} Detroit: " + common.short_line(test_report) + f" CI {test_report['ci95']}")
    return out


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10: C renamed alpha
    df = common.load_photos()
    index = pd.read_csv(common.models_dir / "features_index.csv", dtype={"image_id": str})
    assert list(index["image_id"]) == list(df["image_id"]), "feature order does not match manifest"
    feats = np.load(common.models_dir / "features_vitl14.npy")
    train_df = common.train_part(df)
    test_df = common.test_part(df)
    x_train = feats[train_df.index.values]
    y_train = train_df["y"].values
    x_test = feats[test_df.index.values]
    folds = common.make_folds(train_df)
    print(f"train {len(train_df)} photos / {train_df['road'].nunique()} roads, "
          f"test {len(test_df)} photos / {test_df['road'].nunique()} roads", flush=True)
    print("train per class:", np.bincount(y_train), " test per class:", np.bincount(test_df["y"]))

    base = {"val": common.baseline_reports(train_df, train_df),
            "detroit": common.baseline_reports(train_df, test_df)}
    common.save_json(base, common.models_dir / "metrics_baselines.json")
    print("majority baseline Detroit: " + common.short_line(base["detroit"]["majority"]))
    print("prior baseline Detroit:    " + common.short_line(base["detroit"]["prior"]))

    run("lr", lr_grid, x_train, y_train, folds, train_df, x_test, test_df)
    run("mlp", mlp_grid, x_train, y_train, folds, train_df, x_test, test_df)


if __name__ == "__main__":
    main()
