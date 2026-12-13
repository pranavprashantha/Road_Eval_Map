"""Print the markdown result tables for results.md from the metrics_*.json files.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/summarize.py
"""
import json

import common

models = [("logistic probe", "metrics_probe_lr.json"),
          ("MLP probe", "metrics_probe_mlp.json"),
          ("fine-tuned ConvNeXt-T", "metrics_finetune_convnext.json"),
          ("fine-tuned CLIP L/14 (last 2 blocks)", "metrics_finetune_clip_l14.json"),
          ("same, pano weight x3", "metrics_finetune_clip_l14_pano3.json")]


def load(name):
    path = common.models_dir / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def f3(x):
    if x is None:
        return "-"
    return f"{x:.3f}"


def main():
    base = load("metrics_baselines.json")
    print("| model | val 5-fold photo | val fold0 photo | val fold0 road | Detroit photo bal.acc [95% CI] "
          "| Detroit road bal.acc [95% CI] | Detroit road (3+ photos) | Detroit photo macro-F1 "
          "| Detroit good/bad AUC (road) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, key in [("majority class", "majority"), ("random from train prior", "prior")]:
        v = base["val"][key]
        d = base["detroit"][key]
        print(f"| {label} | {f3(v['photo']['balanced_acc'])} | - | {f3(v['road']['balanced_acc'])} "
              f"| {f3(d['photo']['balanced_acc'])} | {f3(d['road']['balanced_acc'])} "
              f"| {f3(d['road_3plus']['balanced_acc'])} | {f3(d['photo']['macro_f1'])} | 0.5 |")
    for label, name in models:
        m = load(name)
        if m is None:
            continue
        oof = m.get("val_oof")
        f0 = m["val_fold0"]
        d = m["detroit"]
        ci = d["ci95"]
        print(f"| {label} | {f3(oof['photo']['balanced_acc']) if oof else '-'} "
              f"| {f3(f0['photo']['balanced_acc'])} | {f3(f0['road']['balanced_acc'])} "
              f"| {f3(d['photo']['balanced_acc'])} [{ci['photo'][0]:.3f}-{ci['photo'][1]:.3f}] "
              f"| {f3(d['road']['balanced_acc'])} [{ci['road'][0]:.3f}-{ci['road'][1]:.3f}] "
              f"| {f3(d['road_3plus']['balanced_acc'])} | {f3(d['photo']['macro_f1'])} "
              f"| {f3(d['road']['good_bad_auc'])} |")

    print()
    print("| model | val NYC | val SF | val pano | val flat | val good/bad AUC (photo) "
          "| Detroit pano | Detroit predicted good / medium / bad (photos) |")
    print("|---|---|---|---|---|---|---|---|")
    for label, name in models:
        m = load(name)
        if m is None:
            continue
        v = m["val_fold0"]
        d = m["detroit"]
        cm = d["photo"]["confusion"]
        pred_counts = [cm[0][j] + cm[1][j] + cm[2][j] for j in range(3)]
        print(f"| {label} | {f3(v['by_city']['NYC']['photo']['balanced_acc'])} "
              f"| {f3(v['by_city']['SF']['photo']['balanced_acc'])} "
              f"| {f3(v['by_type']['pano']['photo']['balanced_acc'])} "
              f"| {f3(v['by_type']['flat']['photo']['balanced_acc'])} "
              f"| {f3(v['photo']['good_bad_auc'])} "
              f"| {f3(d['by_type']['pano']['photo']['balanced_acc'])} "
              f"| {pred_counts[0]} / {pred_counts[1]} / {pred_counts[2]} |")


if __name__ == "__main__":
    main()
