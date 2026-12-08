"""K-means clustering from scratch (NumPy), used to find an image's dominant colours.

    1. initialise k centres            (k-means++ : spread-out seeds, or plain random)
    2. assign every pixel to its nearest centre
    3. move each centre to the mean of its pixels
    4. repeat 2–3 until centres stop moving

Clustering happens in CIELAB colour space, where straight-line distance roughly
matches how different two colours *look* to a person (RGB distance does not).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------------ colour spaces
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb in [0,255], shape (n,3) → CIELAB (D65)."""
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[:, 0] + 16) / 116
    fx, fz = fy + lab[:, 1] / 500, fy - lab[:, 2] / 200
    f = np.stack([fx, fy, fz], axis=1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = xyz @ M.T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c * 255, 0, 255)


# ------------------------------------------------------------------ k-means
@dataclass
class KMeansResult:
    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    history: list = field(default_factory=list)   # inertia after every iteration
    iterations: int = 0


def _init(X, k, rng, method):
    if method == "random":
        return X[rng.choice(len(X), k, replace=False)].copy()
    centers = [X[rng.integers(len(X))]]                      # k-means++
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(1))
    return np.array(centers)


def kmeans(X: np.ndarray, k: int, init: str = "k-means++", max_iter: int = 100, tol: float = 1e-4, seed: int = 0) -> KMeansResult:
    rng = np.random.default_rng(seed)
    C = _init(X, k, rng, init)
    history = []
    for it in range(1, max_iter + 1):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)     # n × k squared distances
        labels = d.argmin(1)
        history.append(float(d[np.arange(len(X)), labels].sum()))
        newC = np.array([X[labels == j].mean(0) if (labels == j).any() else X[rng.integers(len(X))] for j in range(k)])
        shift = np.abs(newC - C).max()
        C = newC
        if shift < tol:
            break
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
    labels = d.argmin(1)
    return KMeansResult(C, labels, float(d[np.arange(len(X)), labels].sum()), history, it)


# ------------------------------------------------------------------ palette API
def extract_palette(img_rgb: np.ndarray, k: int = 6, sample: int = 12000, seed: int = 0) -> dict:
    """img_rgb: H×W×3 uint8. Returns palette (sorted by share) + a recoloured image."""
    pixels = img_rgb.reshape(-1, 3).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pixels), min(sample, len(pixels)), replace=False)   # fit on a sample: fast
    res = kmeans(rgb_to_lab(pixels[idx]), k, seed=seed)
    lab_all = rgb_to_lab(pixels)
    labels = np.concatenate([((lab_all[i:i + 50000, None] - res.centers[None]) ** 2).sum(2).argmin(1)
                             for i in range(0, len(lab_all), 50000)])
    rgb_centers = lab_to_rgb(res.centers).round().astype(int)
    share = np.bincount(labels, minlength=k) / len(labels)
    order = np.argsort(-share)
    palette = [{"hex": "#%02x%02x%02x" % tuple(rgb_centers[j]), "rgb": rgb_centers[j].tolist(),
                "share": round(float(share[j]), 4)} for j in order]
    recolored = rgb_centers[labels].reshape(img_rgb.shape).astype(np.uint8)
    return {"palette": palette, "recolored": recolored, "iterations": res.iterations, "history": res.history}
