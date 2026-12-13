"""Evaluate a fine-tuned model (train_finetune.py output) on NYC + SF validation and, once,
on Detroit.

The validation numbers come from val_probs.npy saved at the best epoch (grouped fold 0).
Detroit photos are run through the saved best checkpoint with no test-time tricks.

Writes data/models/metrics_finetune_<tag>.json and confusion PNGs in data/models/confusion/,
and data/models/finetune_<tag>/detroit_probs.npy.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/evaluate.py --tag convnext
"""
import json
import argparse

import numpy as np
import torch

import common
import train_finetune


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    run_dir = common.models_dir / f"finetune_{args.tag}"
    with open(run_dir / "config.json") as f:
        config = json.load(f)

    df = common.load_photos()
    pool = common.train_part(df).copy()
    pool["fold"] = common.make_folds(pool)
    val_df = pool[pool["fold"] == 0]
    test_df = common.test_part(df)

    val_probs = np.load(run_dir / "val_probs.npy")
    val_report = common.full_report(val_df, val_probs)

    model, out_w, out_h, mean, std, _ = train_finetune.build_model(config["arch"], config["unfreeze"])
    state = torch.load(run_dir / "best.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    model = model.to("cuda")
    test_set = train_finetune.PhotoSet(test_df, out_w, out_h, mean, std, train=False)
    loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=False, num_workers=8)
    test_probs = train_finetune.predict(model, loader, "cuda")
    np.save(run_dir / "detroit_probs.npy", test_probs.astype(np.float32))
    test_report = common.full_report(test_df, test_probs, with_ci=True)

    name = f"finetune_{args.tag}"
    out = {"model": name, "config": config, "val_fold0": val_report, "detroit": test_report}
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
    print("Detroit good/bad AUC photo", test_report["photo"]["good_bad_auc"],
          "road", test_report["road"]["good_bad_auc"])


if __name__ == "__main__":
    main()
