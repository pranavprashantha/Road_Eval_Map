"""Step 3: fine-tune a pretrained image network on NYC + SF road photos.

Architectures (--arch):
  convnext_tiny  torchvision ConvNeXt-Tiny (ImageNet weights), all layers trained,
                 input 240 x 320 (keeps the 4:3 crop shape)
  clip_l14       open_clip ViT-L/14 (OpenAI) image tower, only the last --unfreeze blocks
                 trained, input 224 x 224 (squashed)

Split: grouped fold 0 of common.make_folds (by road, stratified by city + class) is the
validation set, folds 1-4 train. Early stopping on validation photo balanced accuracy.
Detroit is not loaded here at all (see evaluate.py).

Loss: cross-entropy with balanced class weights and label smoothing 0.1. --pano-weight > 1
multiplies the loss weight of pano photos (Detroit is all panos).
Augmentation (train only, made on the fly, nothing cached): random crop / small rotation /
flip, random downscale-then-upscale (dashcam -> low-res pano look), blur, haze, raindrops,
glare, colour / brightness jitter, JPEG compression.

Writes data/models/finetune_<tag>/: best.pt (trainable weights), config.json, history.csv,
val_probs.npy.

Run detached, e.g.:
  nohup setsid ~/.venvs/road-eval/bin/python pipeline/model/train_finetune.py --arch convnext_tiny \
      --tag convnext > pipeline/logs/finetune_convnext.log 2>&1 &
"""
import io
import math
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import balanced_accuracy_score

import common

imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]
clip_mean = [0.48145466, 0.4578275, 0.40821073]
clip_std = [0.26862954, 0.26130258, 0.27577711]


# ---------- augmentation ----------

def random_crop(img, rng):
    """Random crop keeping 55-100% of the area, aspect a bit jittered."""
    w, h = img.size
    area = rng.uniform(0.55, 1.0)
    cw = min(w, int(w * math.sqrt(area) * rng.uniform(0.9, 1.1)))
    ch = min(h, int(h * math.sqrt(area)))
    x = rng.randint(0, w - cw)
    y = rng.randint(0, h - ch)
    return img.crop((x, y, x + cw, y + ch))


def add_raindrops(img, rng):
    """Blurry round blobs, like water drops on a windshield."""
    w, h = img.size
    blurred = img.filter(ImageFilter.GaussianBlur(rng.uniform(3, 8)))
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(rng.randint(8, 40)):
        r = rng.uniform(3, 18) * w / 320
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h)
        draw.ellipse([cx - r, cy - r * rng.uniform(0.7, 1.3), cx + r, cy + r], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.5))
    return Image.composite(blurred, img, mask)


def add_haze(img, rng):
    level = rng.randint(170, 230)
    fog = Image.new("RGB", img.size, (level, level, level))
    return Image.blend(img, fog, rng.uniform(0.1, 0.4))


def add_glare(img, rng):
    """A bright round spot that fades out (sun glare)."""
    w, h = img.size
    cx = rng.uniform(0, w)
    cy = rng.uniform(0, h * 0.6)
    radius = rng.uniform(0.2, 0.6) * w
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    spot = np.clip(1.0 - dist, 0, 1) ** 2 * rng.uniform(0.4, 0.9)
    a = np.asarray(img, dtype=np.float32)
    a = a + (255.0 - a) * spot[:, :, None]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def jpeg_compress(img, rng):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(25, 75))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment(img, out_w, out_h, rng):
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-5, 5), resample=Image.BILINEAR)
    img = random_crop(img, rng)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.resize((out_w, out_h), Image.BILINEAR)
    if rng.random() < 0.5:  # low-res look (Detroit pano crops hold about 235 real px across)
        small_w = rng.randint(110, 260)
        small_h = max(1, int(small_w * out_h / out_w))
        img = img.resize((small_w, small_h), Image.BILINEAR).resize((out_w, out_h), Image.BILINEAR)
    if rng.random() < 0.15:
        img = add_raindrops(img, rng)
    if rng.random() < 0.15:
        img = add_haze(img, rng)
    if rng.random() < 0.15:
        img = add_glare(img, rng)
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.4))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.8)))
    if rng.random() < 0.3:
        img = jpeg_compress(img, rng)
    return img


class PhotoSet(torch.utils.data.Dataset):
    def __init__(self, df, out_w, out_h, mean, std, train):
        self.paths = list(df["path_384"])
        self.y = list(df["y"])
        self.pano = list(df["is_pano"])
        self.out_w = out_w
        self.out_h = out_h
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.train = train
        self.rng = random.Random(common.seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(common.project_dir / self.paths[i]) as f:
            img = f.convert("RGB")
        if self.train:
            img = augment(img, self.out_w, self.out_h, self.rng)
        else:
            img = img.resize((self.out_w, self.out_h), Image.BILINEAR)
        a = (np.asarray(img, dtype=np.float32) / 255.0 - self.mean) / self.std
        x = torch.from_numpy(a.transpose(2, 0, 1).copy())
        return x, self.y[i], float(self.pano[i])


def worker_init(worker_id):
    """Each data worker gets its own fixed random stream."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(common.seed * 1000 + worker_id + 17 * torch.initial_seed() % 997)


# ---------- models ----------

class ClipClassifier(nn.Module):
    def __init__(self, unfreeze):
        super().__init__()
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai",
                                                            force_quick_gelu=True)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        blocks = self.visual.transformer.resblocks
        for block in blocks[len(blocks) - unfreeze:]:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.visual.ln_post.parameters():
            p.requires_grad = True
        self.visual.proj.requires_grad = True
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, 3))

    def forward(self, x):
        emb = self.visual(x)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return self.head(emb * 10.0)


def build_model(arch, unfreeze=4):
    """Return (model, input width, input height, mean, std, head parameter names)."""
    if arch == "convnext_tiny":
        import torchvision
        model = torchvision.models.convnext_tiny(
            weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, 3))
        return model, 320, 240, imagenet_mean, imagenet_std, "classifier.2"
    if arch == "clip_l14":
        return ClipClassifier(unfreeze), 224, 224, clip_mean, clip_std, "head"
    raise ValueError(arch)


def trainable_state(model):
    """Only the parameters that are trained (keeps the CLIP checkpoint small).
    Neither model has batch-norm buffers, so the trained parameters are all that changes.
    Load with model.load_state_dict(state, strict=False)."""
    state = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            state[name] = p.detach().cpu().clone()
    return state


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.to(device, non_blocking=True))
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="convnext_tiny")
    parser.add_argument("--tag", default="convnext")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4, help="backbone learning rate")
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze", type=int, default=4, help="clip_l14: trained last blocks")
    parser.add_argument("--pano-weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    random.seed(common.seed)
    np.random.seed(common.seed)
    torch.manual_seed(common.seed)
    device = "cuda"
    out_dir = common.models_dir / f"finetune_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = common.load_photos()
    pool = common.train_part(df).copy()
    pool["fold"] = common.make_folds(pool)
    train_df = pool[pool["fold"] != 0]
    val_df = pool[pool["fold"] == 0]
    print(f"train {len(train_df)} photos / {train_df['road'].nunique()} roads, "
          f"val {len(val_df)} photos / {val_df['road'].nunique()} roads", flush=True)

    model, out_w, out_h, mean, std, head_name = build_model(args.arch, args.unfreeze)
    model = model.to(device)
    train_set = PhotoSet(train_df, out_w, out_h, mean, std, train=True)
    val_set = PhotoSet(val_df, out_w, out_h, mean, std, train=False)
    gen = torch.Generator()
    gen.manual_seed(common.seed)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch, shuffle=True,
                                               num_workers=args.workers, drop_last=True,
                                               worker_init_fn=worker_init, generator=gen,
                                               pin_memory=True, persistent_workers=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=64, shuffle=False,
                                             num_workers=args.workers, pin_memory=True)

    counts = np.bincount(train_df["y"].values, minlength=3)
    class_w = torch.tensor(len(train_df) / (3.0 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.1)

    head_params = []
    body_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(head_name):
            head_params.append(p)
        else:
            body_params.append(p)
    print(f"trainable: body {sum(p.numel() for p in body_params) / 1e6:.1f} M, "
          f"head {sum(p.numel() for p in head_params)}", flush=True)
    opt = torch.optim.AdamW([{"params": body_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}], weight_decay=0.05)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup = steps_per_epoch

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    config = vars(args).copy()
    config.update({"out_w": out_w, "out_h": out_h, "mean": mean, "std": std,
                   "n_train": len(train_df), "n_val": len(val_df)})
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    history = []
    best = -1.0
    bad_epochs = 0
    t_start = time.time()
    val_y = val_df["y"].values
    val_pano = val_df["is_pano"].values
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        total = 0.0
        n = 0
        for x, y, pano in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device)
            pano = pano.to(device)
            w = class_w[y] * (1.0 + (args.pano_weight - 1.0) * pano)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = (loss_fn(logits.float(), y) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        probs = predict(model, val_loader, device)
        pred = probs.argmax(axis=1)
        rep = common.full_report(val_df, probs)
        row = {"epoch": epoch + 1, "train_loss": round(total / n, 4),
               "val_bal_acc": rep["photo"]["balanced_acc"],
               "val_road_bal_acc": rep["road"]["balanced_acc"],
               "val_pano_bal_acc": round(float(balanced_accuracy_score(val_y[val_pano],
                                                                       pred[val_pano])), 4),
               "val_flat_bal_acc": round(float(balanced_accuracy_score(val_y[~val_pano],
                                                                       pred[~val_pano])), 4),
               "seconds": round(time.time() - t0)}
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(json.dumps(row), flush=True)
        if row["val_bal_acc"] > best:
            best = row["val_bal_acc"]
            bad_epochs = 0
            torch.save(trainable_state(model), out_dir / "best.pt")
            np.save(out_dir / "val_probs.npy", probs.astype(np.float32))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stop", flush=True)
                break
    print(f"best val bal acc {best:.4f}, total {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
