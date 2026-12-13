"""Frozen CLIP image embeddings for every photo in manifest.csv (all cities, all quality flags).

Backbone: open_clip ViT-L/14 (OpenAI weights), fp16 on the GPU.
Input: the 384 px crop, squashed to 224 x 224 (no center crop, so the whole road view is kept;
the 4:3 -> 1:1 squash is mild).
Output (row order = manifest order):
  data/models/features_vitl14.npy        (n, 768) L2-normalised image embeddings
  data/models/features_vitl14_vflip.npy  (n, 768) same for the photo flipped upside down
                                         (used by quality_clip.py to spot upside-down photos)
  data/models/features_index.csv         image_id per row

Run:  ~/.venvs/road-eval/bin/python pipeline/model/features.py
"""
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common

model_name = "ViT-L-14"
pretrained = "openai"
input_size = 224
batch_size = 64


def load_clip(device):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained,
                                                      force_quick_gelu=True)
    model = model.to(device).eval().half()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, tokenizer


def to_tensor(img):
    """PIL image -> normalised (3, 224, 224) float tensor (CLIP mean / std)."""
    img = img.convert("RGB").resize((input_size, input_size), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    a = (a - mean) / std
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def embed_paths(model, paths, device, flip_vertical=False):
    """L2-normalised image embeddings for a list of image paths."""
    out = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for p in paths[start:start + batch_size]:
            with Image.open(common.project_dir / p) as img:
                if flip_vertical:
                    img = img.transpose(Image.FLIP_TOP_BOTTOM)
                batch.append(to_tensor(img))
        x = torch.stack(batch).to(device).half()
        with torch.no_grad():
            emb = model.encode_image(x)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        out.append(emb.float().cpu().numpy())
        if (start // batch_size) % 20 == 0:
            print(f"  {start + len(batch)}/{len(paths)}", flush=True)
    return np.concatenate(out)


def main():
    t0 = time.time()
    device = "cuda"
    common.models_dir.mkdir(parents=True, exist_ok=True)
    df = common.load_photos(use_clip=False)
    print(f"{len(df)} photos", flush=True)
    model, _ = load_clip(device)
    paths = list(df["path_384"])
    feats = embed_paths(model, paths, device)
    np.save(common.models_dir / "features_vitl14.npy", feats.astype(np.float32))
    pd.DataFrame({"image_id": df["image_id"]}).to_csv(common.models_dir / "features_index.csv",
                                                      index=False)
    print("upside-down copies", flush=True)
    flipped = embed_paths(model, paths, device, flip_vertical=True)
    np.save(common.models_dir / "features_vitl14_vflip.npy", flipped.astype(np.float32))
    print(f"done in {time.time() - t0:.0f} s, shape {feats.shape}", flush=True)


if __name__ == "__main__":
    main()
