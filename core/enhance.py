"""Underwater enhancement stages. Images are BGR uint8 (OpenCV convention)."""
import cv2
import numpy as np


def compensate_red(img, alpha=1.0):
    """Red-channel compensation (after Ancuti et al., 2018).
    Water absorbs red first, so borrow signal from the better-preserved green."""
    f = img.astype(np.float32) / 255.0
    g, r = f[..., 1], f[..., 2]
    gap = max(float(g.mean() - r.mean()), 0.0)
    f[..., 2] = np.clip(r + alpha * gap * (1 - r) * g, 0, 1)
    return (f * 255).round().astype(np.uint8)


def gray_world(img, max_gain=2.0):
    """White balance: assume the average scene colour is grey. Gain is capped."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gains = np.clip(means.mean() / (means + 1e-6), 1 / max_gain, max_gain)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def dehaze(img, strength=0.6, patch=15):
    """Underwater Dark Channel Prior: dark channel from blue and green only."""
    f = img.astype(np.float32) / 255.0
    kernel = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(f[..., :2].min(axis=2), kernel)
    # Background light: mean of pixels with the brightest 0.1% dark-channel values
    n = max(dark.size // 1000, 1)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    light = np.maximum(f.reshape(-1, 3)[idx].mean(axis=0), 0.1)
    t = 1 - strength * cv2.erode((f / light)[..., :2].min(axis=2), kernel)
    # Refine transmission with a guided filter (box-filter form) to avoid halos
    guide = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    box = lambda x: cv2.boxFilter(x, -1, (41, 41))
    mg, mt = box(guide), box(t)
    a = (box(guide * t) - mg * mt) / (box(guide * guide) - mg * mg + 1e-3)
    t = np.clip(box(a) * guide + box(mt - a * mg), 0.25, 1)[..., None]
    out = (f - light) / t + light
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def clahe(img, clip=1.0):
    """Local contrast enhancement on lightness only, so hues are preserved."""
    if clip <= 0:
        return img.copy()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    op = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma_correct(img, gamma=1.0):
    """gamma > 1 brightens, gamma < 1 darkens."""
    table = ((np.arange(256) / 255.0) ** (1.0 / gamma) * 255).round().astype(np.uint8)
    return cv2.LUT(img, table)


def sharpen(img, amount=0.2):
    """Unsharp masking."""
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


DEFAULTS = {"red": 1.0, "dehaze": 0.4, "clahe": 1.0, "gamma": 1.0, "sharpen": 0.2}
LIMITS = {"red": (0, 2), "dehaze": (0, 0.95), "clahe": (0, 5),
          "gamma": (0.5, 2), "sharpen": (0, 2)}


def enhance(img, **params):
    """Run the full pipeline. Returns [(stage_name, image), ...]; last is final."""
    p = {**DEFAULTS, **params}
    stages = []

    def add(name, out):
        stages.append((name, out))
        return out

    x = add("Red compensation", compensate_red(img, p["red"]))
    x = add("White balance", gray_world(x))
    x = add("Dehazing", dehaze(x, p["dehaze"]))
    x = add("Contrast (CLAHE)", clahe(x, p["clahe"]))
    x = add("Gamma", gamma_correct(x, p["gamma"]))
    add("Sharpening", sharpen(x, p["sharpen"]))
    return stages
