"""Image quality metrics."""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def entropy(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p = np.bincount(gray.ravel(), minlength=256) / gray.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def uciqe(img):
    """UCIQE (Yang & Sowmya, 2015): chroma spread, luminance contrast, saturation.
    Scaling differs between published codes: compare only values from this file."""
    lab = rgb2lab(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    L = lab[..., 0] / 100.0
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100.0
    contrast = np.percentile(L, 99) - np.percentile(L, 1)
    sat = np.mean(chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-12))
    return float(0.4680 * chroma.std() + 0.2745 * contrast + 0.2576 * sat)


def full_reference(img, ref):
    """PSNR and SSIM against a ground-truth reference (e.g. UIEB reference-890)."""
    if img.shape != ref.shape:
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    return {
        "psnr": float(min(peak_signal_noise_ratio(ref, img, data_range=255), 100.0)),
        "ssim": float(structural_similarity(ref, img, channel_axis=2, data_range=255)),
    }


def no_reference(img):
    return {"uciqe": uciqe(img), "entropy": entropy(img)}
