"""Sanity check: does the full-city feature path (full_photos.py) match what probe.pkl was trained on?

Runs the full-city GPU code (full_photos.Embedder: CLIP ViT-L/14, global 224 view + 6 road tiles,
CLIP quality check) on the labeled Detroit photos in data/photos/, building the inputs exactly like
full_photos.work() does (384 crop squashed to 224 with BICUBIC, 6 tiles of the 768 crop) and storing
them as float16 like features/part_*.npz. Then it compares with the training features
(data/models/features_vitl14*.npy), the CLIP filter (clip_quality.csv) and the earlier predictions
(data/export/detroit_photo_preds.csv, eval_by_condition.csv).

Also compares the 28 photos that are both in data/photos/ and in data/detroit_full/ (downloaded and
cropped twice): an end-to-end check of the crop step.

Read-only for data/photos/ and data/models/. Writes data/export/sanity_check.json.

Run:  ~/.venvs/road-eval/bin/python pipeline/model/check_full_path.py
"""
import sys
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import common
import calibrate
import infer_detroit
import experiments_probe

sys.path.append(str(Path(__file__).resolve().parent.parent))
import full_common as fc  # noqa: E402
import full_photos  # noqa: E402

batch = 32


def make_inputs(path_384, path_768):
    """Same arrays as full_photos.work(): 224 global view + 6 road tiles (uint8)."""
    small = Image.open(common.project_dir / path_384).convert("RGB")
    big = Image.open(common.project_dir / path_768).convert("RGB")
    if big.size != (768, 576):
        big = big.resize((768, 576), Image.BICUBIC)
    arrays = [np.asarray(small.resize((224, 224), Image.BICUBIC), dtype=np.uint8)]
    for ty in [230, 352]:
        for tx in [0, 272, 544]:
            arrays.append(np.asarray(big.crop((tx, ty, tx + 224, ty + 224)), dtype=np.uint8))
    return np.stack(arrays)


def cos_rows(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def predict(saved, feats):
    x = saved["scaler"].transform(feats)
    return calibrate.apply_calibration(saved["calibration"], saved["model"].predict_proba(x))


def main():
    t0 = time.time()
    df = common.load_photos()
    det_all = df[df["city"] == common.test_city]
    print(f"{len(det_all)} labeled Detroit photos", flush=True)

    emb = full_photos.Embedder()
    g_list, t_list, checks = [], [], []
    rows = list(zip(det_all["path_384"], det_all["path_768"]))
    for start in range(0, len(rows), batch):
        inputs = np.stack([make_inputs(a, b) for a, b in rows[start:start + batch]])
        g, f, t = emb.embed(inputs)
        checks.extend(emb.clip_quality(g, f))
        g_list.append(g.astype(np.float16))  # stored like features/part_*.npz
        t_list.append(t.astype(np.float16))
    new_feats = np.concatenate([np.concatenate(g_list), np.concatenate(t_list)], axis=1).astype(np.float32)
    print(f"embedded in {time.time() - t0:.0f} s", flush=True)

    old_all = experiments_probe.load_features("both")
    old_feats = old_all[det_all.index.values]
    cos_g = cos_rows(new_feats[:, :768], old_feats[:, :768])
    cos_t = cos_rows(new_feats[:, 768:], old_feats[:, 768:])

    # CLIP filter agreement (on photos that passed the cheap filter)
    new_clip_ok = np.array([c[3] for c in checks])
    clip_agree = float((new_clip_ok == det_all["clip_ok"].values).mean())

    with open(common.models_dir / "final" / "probe.pkl", "rb") as f:
        saved = pickle.load(f)
    p_new = predict(saved, new_feats)
    p_old = predict(saved, old_feats)
    usable = det_all["usable"].values
    p_diff = np.abs(p_new - p_old)[usable].max(axis=1)
    same_class = float((p_new.argmax(1) == p_old.argmax(1))[usable].mean())

    # compare with the earlier export's per-photo predictions
    earlier = pd.read_csv(common.data_dir / "export" / "detroit_photo_preds.csv", dtype={"image_id": str})
    earlier = earlier.set_index("image_id")
    det_u = det_all[usable].copy()
    det_u["p_good"] = p_new[usable, 0]
    det_u["p_medium"] = p_new[usable, 1]
    det_u["p_bad"] = p_new[usable, 2]
    e = earlier.loc[det_u["image_id"]]
    vs_earlier = float(np.abs(det_u[["p_good", "p_medium", "p_bad"]].values
                              - e[["p_good", "p_medium", "p_bad"]].values).max())

    # road level, same steps as infer_detroit.py, on the test roads of eval_by_condition.csv
    with open(common.data_dir / "export" / "cutoffs.json") as f:
        cutoffs = json.load(f)["cutoffs_on_raw"]
    roads = det_u.groupby("segment_id").agg(n=("image_id", "size"), p0=("p_good", "mean"),
                                            p1=("p_medium", "mean"), p2=("p_bad", "mean"))
    mp = roads[["p0", "p1", "p2"]].values
    roads["condition"] = infer_detroit.to_condition(infer_detroit.to_score(infer_detroit.raw_value(mp), cutoffs))
    ev = pd.read_csv(common.data_dir / "export" / "eval_by_condition.csv", dtype={"segment_id": str})
    ev = ev.set_index("segment_id")
    test = ev[(ev["split"] == "test") & ev["fresh_label_ok"]]
    new_cond = roads.loc[test.index, "condition"]
    names = infer_detroit.condition_names
    pred_i = np.array([names.index(c) for c in new_cond])
    true_i = np.array([names.index(c) for c in test["true_condition"]])
    road_same = float((new_cond.values == test["condition"].values).mean())

    # end to end: photos downloaded + cropped twice (labeled set and full-city run)
    man = pd.read_csv(fc.full_dir / "manifest.csv", dtype={"image_id": str}, usecols=["image_id", "status"])
    both_ids = sorted(set(man["image_id"]) & set(det_all["image_id"]))
    full_g, full_t = {}, {}
    for p in sorted((fc.full_dir / "features").glob("part_*.npz")):
        part = np.load(p)
        for k, i in enumerate(part["image_id"]):
            if str(i) in both_ids:
                full_g[str(i)] = part["glob"][k].astype(np.float32)
                full_t[str(i)] = part["tiles"][k].astype(np.float32)
    pos = {i: k for k, i in enumerate(det_all["image_id"])}
    e2e_g = [float(cos_rows(full_g[i][None], old_feats[pos[i]][None, :768])[0]) for i in both_ids if i in full_g]
    e2e_t = [float(cos_rows(full_t[i][None], old_feats[pos[i]][None, 768:])[0]) for i in both_ids if i in full_t]
    e2e_feats = np.array([np.concatenate([full_g[i], full_t[i]]) for i in both_ids if i in full_g])
    e2e_old = np.array([old_feats[pos[i]] for i in both_ids if i in full_g])
    e2e_pdiff = np.abs(predict(saved, e2e_feats) - predict(saved, e2e_old)).max(axis=1) if len(e2e_feats) else np.zeros(0)

    report = {
        "photos": int(len(det_all)), "usable_photos": int(usable.sum()),
        "cosine_global": {"min": round(float(cos_g.min()), 5), "mean": round(float(cos_g.mean()), 5)},
        "cosine_tiles": {"min": round(float(cos_t.min()), 5), "mean": round(float(cos_t.mean()), 5)},
        "clip_filter_agreement": round(clip_agree, 4),
        "photo_prob_max_abs_diff": round(float(p_diff.max()), 4),
        "photo_prob_mean_abs_diff": round(float(p_diff.mean()), 5),
        "photo_same_top_class": round(same_class, 4),
        "vs_earlier_photo_preds_max_abs_diff": round(vs_earlier, 4),
        "test_roads": int(len(test)),
        "test_roads_same_condition_as_earlier": round(road_same, 4),
        "test_roads_exact": round(float((pred_i == true_i).mean()), 3),
        "test_roads_within_one": round(float((np.abs(pred_i - true_i) <= 1).mean()), 3),
        "earlier_eval_summary": json.load(open(common.data_dir / "export" / "eval_summary.json")),
        "end_to_end_overlap_photos": len(e2e_g),
        "end_to_end_cosine_global": [round(min(e2e_g), 4), round(float(np.mean(e2e_g)), 4)] if e2e_g else None,
        "end_to_end_cosine_tiles": [round(min(e2e_t), 4), round(float(np.mean(e2e_t)), 4)] if e2e_t else None,
        "end_to_end_prob_diff_median_max": [round(float(np.median(e2e_pdiff)), 4), round(float(e2e_pdiff.max()), 4)]
        if len(e2e_pdiff) else None,
        "run_seconds": round(time.time() - t0),
    }
    common.save_json(report, common.data_dir / "export" / "sanity_check.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
