"""Draw three sample images (no downloads needed): sunset, forest, city at night."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)
W, H = 640, 420
rng = np.random.default_rng(7)


def gradient(top, bottom, h=H):
    t = np.linspace(0, 1, h)[:, None, None]
    return (np.array(top) * (1 - t) + np.array(bottom) * t).repeat(W, 1)


def sunset():
    img = Image.fromarray(gradient((40, 30, 90), (250, 140, 70)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse((250, 210, 390, 350), fill=(255, 210, 110))
    d.rectangle((0, 300, W, H), fill=(30, 60, 110))
    for y in range(305, H, 7):
        d.line((rng.integers(200, 300), y, rng.integers(340, 440), y), fill=(240, 170, 90), width=2)
    d.polygon([(0, 300), (120, 230), (230, 300)], fill=(25, 20, 45))
    d.polygon([(420, 300), (540, 210), (W, 300)], fill=(25, 20, 45))
    return img.filter(ImageFilter.GaussianBlur(1.2))


def forest():
    img = Image.fromarray(gradient((170, 210, 230), (220, 235, 225)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 320, W, H), fill=(90, 70, 45))
    for layer, col in enumerate([(70, 120, 90), (40, 95, 60), (20, 60, 35)]):
        for _ in range(14):
            x, h = rng.integers(-20, W), rng.integers(120, 260) + layer * 30
            d.polygon([(x, 340 - h), (x - 45, 340), (x + 45, 340)], fill=col)
    return img.filter(ImageFilter.GaussianBlur(0.8))


def city():
    img = Image.fromarray(gradient((10, 12, 35), (55, 30, 80)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    x = 0
    while x < W:
        w, h = rng.integers(40, 90), rng.integers(120, 330)
        d.rectangle((x, H - h, x + w, H), fill=(20, 22, 40))
        for wy in range(H - h + 10, H - 10, 16):
            for wx in range(x + 6, x + w - 8, 12):
                if rng.random() < 0.4:
                    d.rectangle((wx, wy, wx + 6, wy + 8), fill=tuple(rng.choice([(255, 200, 90), (120, 220, 255), (255, 90, 170)])))
        x += w + 4
    return img


for name, fn in [("sunset", sunset), ("forest", forest), ("city", city)]:
    fn().save(OUT / f"{name}.png")
    print("wrote", OUT / f"{name}.png")
