import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paletta.kmeans import extract_palette, kmeans, lab_to_rgb, rgb_to_lab  # noqa: E402


def test_lab_roundtrip():
    rgb = np.random.default_rng(0).integers(0, 256, (200, 3)).astype(float)
    assert np.abs(lab_to_rgb(rgb_to_lab(rgb)) - rgb).max() < 1.0


def test_finds_obvious_clusters():
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0, 0], [50, 50, 50], [100, 0, 0]], float)
    X = np.concatenate([c + rng.normal(0, 1, (100, 3)) for c in centres])
    res = kmeans(X, 3, seed=0)
    found = sorted(res.centers.round().tolist())
    assert np.allclose(found, sorted(centres.tolist()), atol=1)


def test_inertia_never_increases():
    X = np.random.default_rng(2).random((500, 3))
    h = kmeans(X, 5, seed=0).history
    assert all(b <= a + 1e-9 for a, b in zip(h, h[1:]))


def test_palette_shares_sum_to_one_and_exact_colours_recovered():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:20] = (255, 0, 0)
    img[20:] = (0, 0, 255)
    pal = extract_palette(img, 2)["palette"]
    assert abs(sum(p["share"] for p in pal) - 1) < 1e-6
    assert {p["hex"] for p in pal} == {"#ff0000", "#0000ff"}
