"""Cheap photo quality checks for the cropped road view (numpy + Pillow only, no deep learning).

Used by download_photos.py right after cropping. All scores are computed on a 384 x 288
grayscale copy of the crop, so they are the same for the 384 and 768 px outputs.
Pano crops only hold about 235 real pixels across (a 70 deg view cut down to about 41 deg of a
2048 px pano), so they are scored on a copy at that real size instead (download_photos.py passes
it in). Scoring the stretched-up copy made almost every Detroit pano look "blurry".

Scores:
  sharpness       variance of the Laplacian (low = blurry, rain, motion blur)
  contrast        std of the gray values (low = fog, haze, glare wash-out)
  brightness      mean gray value of the road half (bottom 50%) (low = night, high = over-exposed)
  dark_frac       share of road-half pixels darker than 25 (night, dashboard)
  bright_frac     share of road-half pixels brighter than 245 (glare on the road)
                  (the three exposure scores skip the top half: a blown-out sky does not matter)
  edge_density    share of pixels with a strong gradient (low = rain / haze / blur)
  local_contrast  median std of 16x16 blocks (logged only: smooth new asphalt is low too,
                  so using it would reject good roads)
  blur_blocks     share of 48x48 blocks that are almost flat (rain drops, smeared windshield)
  bottom_std      gray std of the bottom 15% band
  bottom_edges    edge density of the bottom 15% band
                  (both low = a smooth hood, dashboard or car roof was left in the crop)
  bottom_yellow   share of strong yellow/orange pixels in the bottom 30% (the yellow camera
                  mount on some Detroit cars; lane lines are thin and stay well below the limit)
  top_bottom_diff mean gray of the top 25% minus the bottom 25% (very negative = upside down,
                  the bright sky ended up at the bottom)

judge() turns the scores into quality_ok (True/False) and a reason text.
The thresholds below were picked on the 450 trial photos: score spread per city / photo type,
then checked by eye on the kept / rejected sheets. They are set loose on purpose, because a
strict filter mostly threw out smooth (good) or bright concrete roads, which would bias the classes.
"""
import numpy as np
from PIL import Image

# ---------- thresholds ----------
min_sharpness = 60.0        # variance of Laplacian
min_contrast = 15.0         # gray std (close-up road shots are 16-25 and fine)
min_brightness = 50.0       # road-half mean gray, below = night / dusk (overcast days are 53-62)
max_brightness = 200.0      # road-half mean gray, above = washed out
max_dark_frac = 0.35        # share of near-black road-half pixels
max_bright_frac = 0.30      # share of blown-out road-half pixels (sunlit concrete reaches 0.19)
min_edge_density = 0.035    # share of strong-gradient pixels (overcast Detroit panos sit at 0.035-0.04)
max_blur_blocks = 0.50      # share of flat 48x48 blocks
hood_max_bottom_std = 2.0   # bottom band almost perfectly flat AND no edges = hood, roof or the
hood_max_bottom_edges = 0.002  # grey nadir fill of a pano (smooth asphalt is std 4-9, kept)
max_bottom_yellow = 0.15    # camera mount in view
# top_bottom_diff is only logged: on the trial it flagged normal photos (-76 to -103) and
# missed the one real upside-down photo (-7). Left for the CLIP check later.

edge_step = 30.0         # gray-level difference that counts as an edge (central difference)
flat_block_lap_var = 25.0  # a 48x48 block with Laplacian variance below this counts as flat
work_size = (384, 288)

score_names = ["sharpness", "contrast", "brightness", "dark_frac", "bright_frac", "edge_density",
               "local_contrast", "blur_blocks", "bottom_std", "bottom_edges", "bottom_yellow",
               "top_bottom_diff"]


def to_gray(img, size):
    """Grayscale float array of the given (width, height)."""
    small = img.convert("L").resize(size, Image.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def laplacian(g):
    """4-neighbour Laplacian (one pixel smaller on each side)."""
    return g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]


def edge_mask(g):
    """True where the gradient is strong (one pixel smaller on each side)."""
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    return np.sqrt(gx * gx + gy * gy) > edge_step


def score_image(img, size=None):
    """Return a dict of quality scores for one cropped PIL image.
    size = (width, height) of the copy to score; default work_size (384 x 288)."""
    if size is None:
        size = work_size
    g = to_gray(img, size)
    h, w = g.shape
    lap = laplacian(g)
    edges = edge_mask(g)

    # local contrast: std of every 16x16 block, take the median
    block_stds = []
    for y in range(0, h - 15, 16):
        for x in range(0, w - 15, 16):
            block_stds.append(g[y:y + 16, x:x + 16].std())

    # flat blocks: 48x48 blocks with almost no Laplacian energy
    flat = 0
    total = 0
    for y in range(0, h - 47, 48):
        for x in range(0, w - 47, 48):
            block = g[y:y + 48, x:x + 48]
            total += 1
            if laplacian(block).var() < flat_block_lap_var:
                flat += 1

    road = g[h // 2:, :]
    band = g[int(h * 0.85):, :]
    band_edges = edge_mask(band)

    # strong yellow / orange in the bottom 30% (camera mount)
    rgb = np.asarray(img.convert("RGB").resize(size, Image.BILINEAR), dtype=np.float32)
    low = rgb[int(h * 0.7):, :, :]
    r = low[:, :, 0]
    gr = low[:, :, 1]
    b = low[:, :, 2]
    yellow = (r > 150) & (gr > 100) & (b < 90) & (r - b > 90)

    scores = {
        "sharpness": float(lap.var()),
        "contrast": float(g.std()),
        "brightness": float(road.mean()),
        "dark_frac": float((road < 25).mean()),
        "bright_frac": float((road > 245).mean()),
        "edge_density": float(edges.mean()),
        "local_contrast": float(np.median(block_stds)),
        "blur_blocks": flat / total,
        "bottom_std": float(band.std()),
        "bottom_edges": float(band_edges.mean()),
        "bottom_yellow": float(yellow.mean()),
        "top_bottom_diff": float(g[:h // 4, :].mean() - g[h - h // 4:, :].mean()),
    }
    for name in scores:
        scores[name] = round(scores[name], 4)
    return scores


def judge(scores):
    """Return (quality_ok, reason). reason is 'ok' or the failed checks joined by ';'."""
    reasons = []
    if scores["brightness"] < min_brightness or scores["dark_frac"] > max_dark_frac:
        reasons.append("dark")
    if scores["brightness"] > max_brightness or scores["bright_frac"] > max_bright_frac:
        reasons.append("overexposed")
    if scores["contrast"] < min_contrast:
        reasons.append("low_contrast")
    if scores["sharpness"] < min_sharpness:
        reasons.append("blurry")
    if scores["edge_density"] < min_edge_density and scores["blur_blocks"] > max_blur_blocks:
        reasons.append("rain_or_haze")
    if scores["bottom_std"] < hood_max_bottom_std and scores["bottom_edges"] < hood_max_bottom_edges:
        reasons.append("hood_or_roof")
    if scores["bottom_yellow"] > max_bottom_yellow:
        reasons.append("camera_mount")
    if reasons:
        return False, ";".join(reasons)
    return True, "ok"


def clip_score(img):
    """Hook for a later CLIP zero-shot check. Returns None for now.

    TODO (needs Pranav's OK before installing torch / open_clip):
      prompts = ["a photo through a rainy windshield", "a blurry dashcam photo at night",
                 "a car dashboard or hood", "a clear view of the road surface"]
      score = softmax(image_emb @ text_embs.T)[clear-road prompt]
    Then add it to score_names and use it in judge() (for example reject if < 0.3).
    """
    return None
