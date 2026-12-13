"""Higher-resolution CLIP features: 6 road tiles per photo instead of one squashed 224 px view.

The 768 x 576 crop is used. Its top 40% is mostly sky / buildings, so the road part
(rows 230-576) is cut into 6 overlapping 224 x 224 tiles at full resolution:
3 across (x = 0, 272, 544) and 2 down (y = 230, 352).
Each tile goes through the same ViT-L/14 as features.py.

Note: Detroit pano crops only hold about 235 real pixels across (they are blown up to 768),
so tiles add real detail for dashcam photos but not for panos.

Output (row order = manifest order):
  data/models/features_vitl14_tiles.npy  (n, 6, 768) float16, L2-normalised per tile

Run:  ~/.venvs/road-eval/bin/python pipeline/model/features_tiles.py
"""
import time

import numpy as np
import torch
from PIL import Image

import common
import features

tile_size = 224
tile_xs = [0, 272, 544]
tile_ys = [230, 352]
photos_per_batch = 16  # 16 photos x 6 tiles = 96 tiles per GPU batch


def photo_tiles(path):
    """List of 6 normalised tile tensors for one photo."""
    out = []
    with Image.open(common.project_dir / path) as f:
        img = f.convert("RGB")
    if img.size != (768, 576):
        img = img.resize((768, 576), Image.BICUBIC)
    for y in tile_ys:
        for x in tile_xs:
            tile = img.crop((x, y, x + tile_size, y + tile_size))
            out.append(features.to_tensor(tile))
    return out


def main():
    t0 = time.time()
    df = common.load_photos(use_clip=False)
    model, _ = features.load_clip("cuda")
    paths = list(df["path_768"])
    n_tiles = len(tile_xs) * len(tile_ys)
    result = np.zeros((len(paths), n_tiles, 768), dtype=np.float16)
    for start in range(0, len(paths), photos_per_batch):
        batch = []
        chunk = paths[start:start + photos_per_batch]
        for p in chunk:
            batch.extend(photo_tiles(p))
        x = torch.stack(batch).to("cuda").half()
        with torch.no_grad():
            emb = model.encode_image(x)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.float().cpu().numpy().reshape(len(chunk), n_tiles, 768)
        result[start:start + len(chunk)] = emb.astype(np.float16)
        if (start // photos_per_batch) % 50 == 0:
            print(f"  {start + len(chunk)}/{len(paths)}  {time.time() - t0:.0f} s", flush=True)
    np.save(common.models_dir / "features_vitl14_tiles.npy", result)
    print(f"done in {time.time() - t0:.0f} s, shape {result.shape}", flush=True)


if __name__ == "__main__":
    main()
