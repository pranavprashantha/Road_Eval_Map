"""CLIP zero-shot quality check (catches what the cheap filter in pipeline/quality.py misses:
raindrops on the windshield, glare, a car right ahead, a dashboard, upside-down photos ...).

Needs features.py to have run (uses the cached ViT-L/14 embeddings, plain and upside-down).

clip_score   = softmax share of the "usable road photo" prompts against all prompts
               (CLIP logit scale 100). High = looks like a clear road photo.
upside_score = how much more "upside-down" the photo looks than its own flipped copy:
               (upside-down prompt - normal prompt) on the photo minus the same on the flipped copy.
               Normal photos are around -7, real upside-down photos +6 to +8.
clip_ok      = False if upside_score > upside_limit, or clip_score < threshold, or
               clip_score < soft_threshold and the top bad prompt is not car_ahead
               (a car ahead in a 0.2-0.5 photo usually still leaves the road visible;
               sidewalks, facades, sky / glare and dashboards in that band do not).
clip_reason  = "ok", "upside_down", or the strongest "bad photo" prompt.

Threshold and limit were picked on NYC + SF only (rejection rates per city x class and the
contact sheets); Detroit only gets the fixed rule applied. Nothing is written to manifest.csv:
  data/models/clip_quality.csv   image_id, clip_score, upside_score, clip_reason, clip_ok
  data/models/clip_quality_stats.json
  data/models/sheets/clip_rejected_<city>.png  (photos that passed the cheap filter but not CLIP)

Run:  ~/.venvs/road-eval/bin/python pipeline/model/quality_clip.py [--explore]
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

import common
import features

# prompts for a usable photo: cover all three classes (smooth new asphalt must score high too)
good_prompts = [
    "a clear photo of a road surface",
    "a photo of an asphalt street taken from a car",
    "a photo of a smooth newly paved road",
    "a photo of a cracked road with potholes",
    "a photo of a patched and worn asphalt street",
    "a photo of a concrete street",
    "a photo of a city street with parked cars",
    "a photo of a street with cars driving ahead",
    "a photo of a street seen from the roof of a car",
]
# prompts for an unusable photo: reason name -> prompt
bad_prompts = {
    "rain": "a photo through a rainy windshield with water drops",
    "glare": "a photo with strong sun glare and lens flare",
    "car_ahead": "a photo where the back of a car or truck right in front fills the whole view",
    "blurry": "a very blurry photo",
    "dashboard": "a photo of a car dashboard or car hood",
    "off_road": "a photo of a sidewalk or a building wall",
    "tilted": "a tilted sideways photo of a building facade",
    "camera_rig": "a close-up photo of a person's back wearing a backpack",
    "dark": "a dark photo taken at night",
    "fog": "a foggy hazy photo",
}
upside_prompts = ["an upside-down photo of a street", "a photo of a street"]

threshold = 0.2       # below this: rejected whatever the reason (chosen on NYC + SF sheets)
soft_threshold = 0.5  # below this: rejected unless the top bad prompt is car_ahead
upside_limit = 3.0    # NYC + SF: the 10 real upside-down photos score 6-8, all others below 1.1
tile_w = 128
tile_h = 96
max_tiles = 100


def text_embeddings(prompts):
    model, tokenizer = features.load_clip("cuda")
    with torch.no_grad():
        t = model.encode_text(tokenizer(prompts).to("cuda"))
        t = t / t.norm(dim=-1, keepdim=True)
    return t.float().cpu().numpy()


def score_all(feats, flipped):
    """Return clip_score, top bad reason and upside_score for every row."""
    bad_names = list(bad_prompts.keys())
    prompts = good_prompts + [bad_prompts[n] for n in bad_names] + upside_prompts
    t = text_embeddings(prompts)
    n_good = len(good_prompts)
    n_bad = len(bad_names)
    logits = 100.0 * feats @ t[:n_good + n_bad].T
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p = p / p.sum(axis=1, keepdims=True)
    score = p[:, :n_good].sum(axis=1)
    top_bad = []
    for k in p[:, n_good:].argmax(axis=1):
        top_bad.append(bad_names[k])
    up_text = t[-2]
    normal_text = t[-1]
    upside = 100.0 * ((feats @ up_text - feats @ normal_text) - (flipped @ up_text - flipped @ normal_text))
    return score, top_bad, upside


def rejection_table(df):
    """Share of cheap-filter-ok photos that the CLIP rule removes, per city x class (%)."""
    base = df[df["quality_ok"]]
    rows = []
    for city in ["NYC", "SF", "Detroit"]:
        for cls in common.class_names:
            part = base[(base["city"] == city) & (base["class"] == cls)]
            removed = int((~part["clip_ok"]).sum())
            rows.append({"city": city, "class": cls, "n": len(part), "removed": removed,
                         "removed_pct": round(100.0 * removed / max(len(part), 1), 1),
                         "kept": len(part) - removed})
    return pd.DataFrame(rows)


def contact_sheet(rows, path, title):
    """Grid of up to max_tiles 128 px tiles with class letter, score and reason on each."""
    rows = rows.head(max_tiles)
    cols = 10
    n_rows = max(1, (len(rows) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * tile_w, n_rows * tile_h + 16), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), title, fill="black")
    k = 0
    for _, r in rows.iterrows():
        with Image.open(common.project_dir / r["path_384"]) as img:
            tile = img.convert("RGB").resize((tile_w, tile_h))
        x = (k % cols) * tile_w
        y = 16 + (k // cols) * tile_h
        sheet.paste(tile, (x, y))
        label = f"{r['class'][0]} {r['clip_score']:.2f} {r['clip_reason']}"
        draw.rectangle([x, y, x + tile_w, y + 11], fill="black")
        draw.text((x + 2, y), label, fill="yellow")
        k += 1
    sheet.save(path)


def spread_pick(rows, n):
    """n rows spread evenly over rows (already sorted)."""
    if len(rows) <= n:
        return rows
    picks = []
    step = len(rows) / n
    for i in range(n):
        picks.append(int(i * step))
    return rows.iloc[picks]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", action="store_true",
                        help="print NYC/SF rejection rates for several thresholds, make band sheets, stop")
    args = parser.parse_args()

    df = common.load_photos(use_clip=False)
    index = pd.read_csv(common.models_dir / "features_index.csv", dtype={"image_id": str})
    assert list(index["image_id"]) == list(df["image_id"]), "feature order does not match manifest"
    feats = np.load(common.models_dir / "features_vitl14.npy")
    flipped = np.load(common.models_dir / "features_vitl14_vflip.npy")
    score, top_bad, upside = score_all(feats, flipped)
    df["clip_score"] = score
    df["upside_score"] = upside
    df["top_bad"] = top_bad
    common.sheets_dir.mkdir(parents=True, exist_ok=True)

    train = df[df["city"].isin(common.train_cities) & df["quality_ok"]]
    if args.explore:
        print("NYC + SF, cheap-filter-ok photos: % removed per city x class")
        for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
            line = f"thr {t:.2f}: "
            for city in common.train_cities:
                for cls in common.class_names:
                    part = train[(train["city"] == city) & (train["class"] == cls)]
                    line += f"{city}-{cls} {100 * (part['clip_score'] < t).mean():5.1f}  "
            print(line)
        print("upside_score > limit (NYC+SF):", int((train["upside_score"] > upside_limit).sum()))
        print("top bad reason among score < 0.35:")
        print(train[train["clip_score"] < 0.35]["top_bad"].value_counts().to_string())
        for city in common.train_cities:
            part = train[train["city"] == city].copy()
            part["clip_reason"] = part["top_bad"]
            for lo, hi in [(0.0, 0.2), (0.2, 0.5)]:
                band = part[(part["clip_score"] >= lo) & (part["clip_score"] < hi)]
                band = spread_pick(band.sort_values("clip_score"), max_tiles)
                contact_sheet(band, common.sheets_dir / f"clip_band_{lo:.1f}_{hi:.1f}_{city}.png",
                              f"{city}: clip_score {lo}-{hi} ({len(band)} shown)")
        return

    upside_flag = df["upside_score"] > upside_limit
    soft_fail = (df["clip_score"] < soft_threshold) & (df["top_bad"] != "car_ahead")
    df["clip_ok"] = (df["clip_score"] >= threshold) & ~soft_fail & ~upside_flag
    reasons = []
    for ok, up, bad in zip(df["clip_ok"], upside_flag, df["top_bad"]):
        if ok:
            reasons.append("ok")
        elif up:
            reasons.append("upside_down")
        else:
            reasons.append(bad)
    df["clip_reason"] = reasons
    out = df[["image_id", "clip_score", "upside_score", "clip_reason", "clip_ok"]].copy()
    out["clip_score"] = out["clip_score"].round(4)
    out["upside_score"] = out["upside_score"].round(3)
    out.to_csv(common.clip_quality_path, index=False)

    table = rejection_table(df)
    print(table.to_string(index=False))
    base = df[df["quality_ok"]]
    removed = base[~base["clip_ok"]]
    stats = {"threshold": threshold, "soft_threshold": soft_threshold, "upside_limit": upside_limit,
             "per_city_class": table.to_dict(orient="records"),
             "reasons_among_removed": removed.groupby("city")["clip_reason"].value_counts()
                                             .unstack(fill_value=0).to_dict(orient="index"),
             "upside_down_total_all_photos": int(upside_flag.sum())}
    usable = df[df["quality_ok"] & df["clip_ok"]]
    usable_roads = usable.groupby(["city", "class"])["road"].nunique().unstack()
    stats["usable_photos_after"] = usable.groupby(["city", "class"]).size().unstack().to_dict(orient="index")
    stats["usable_roads_after"] = usable_roads.to_dict(orient="index")
    common.save_json(stats, common.models_dir / "clip_quality_stats.json")
    print("reasons:", stats["reasons_among_removed"])
    print("usable photos after:", stats["usable_photos_after"])
    print("usable roads after:", stats["usable_roads_after"])

    for city in ["NYC", "SF", "Detroit"]:
        rej = removed[removed["city"] == city].sort_values("clip_score")
        contact_sheet(spread_pick(rej, max_tiles), common.sheets_dir / f"clip_rejected_{city}.png",
                      f"{city}: removed by CLIP (passed cheap filter): {len(rej)}, "
                      f"up to {max_tiles} shown")

    hand = common.data_dir / "trial_photos" / "hand_check.csv"
    if hand.exists():
        h = pd.read_csv(hand)
        if "usable_by_eye" in h and h["usable_by_eye"].notna().any():
            print("hand_check.csv has marks: agreement check not written yet")
        else:
            print("hand_check.csv has no usable_by_eye marks: agreement check skipped")


if __name__ == "__main__":
    main()
