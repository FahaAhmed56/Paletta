"""Charts: convergence, elbow method, k-means++ vs random init, clusters, before/after.

    python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paletta.kmeans import extract_palette, kmeans, lab_to_rgb, rgb_to_lab  # noqa: E402

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
BG, PANEL, GRID, TEXT, MUTED = "#111013", "#1a191d", "#2d2b31", "#ecebee", "#94919b"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "grid.color": GRID, "axes.grid": True,
    "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160, "savefig.facecolor": BG,
})
NAMES = ["sunset", "forest", "city"]
LINE = {"sunset": "#fb923c", "forest": "#4ade80", "city": "#c084fc"}
imgs = {n: np.array(Image.open(ROOT / "samples" / f"{n}.png").convert("RGB")) for n in NAMES}
rng = np.random.default_rng(0)
labs = {n: rgb_to_lab(im.reshape(-1, 3)[rng.choice(im.shape[0] * im.shape[1], 8000, replace=False)].astype(float)) for n, im in imgs.items()}
report = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", OUT / name)


# 01 convergence + elbow -------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
elbow = {}
for n in NAMES:
    r = kmeans(labs[n], 6, seed=0)
    h = np.array(r.history) / r.history[0]
    a1.plot(range(1, len(h) + 1), h, "-o", ms=4, lw=2, color=LINE[n], label=f"{n} ({r.iterations} iterations)")
    ks = list(range(1, 11))
    inert = [kmeans(labs[n], k, seed=0).inertia for k in ks]
    elbow[n] = inert
    a2.plot(ks, np.array(inert) / inert[0], "-o", ms=4, lw=2, color=LINE[n], label=n)
a1.set_xlabel("iteration"); a1.set_ylabel("inertia (relative to iteration 1)")
a1.set_title("Training: k-means converges in a handful of iterations"); a1.legend()
a2.axvline(6, color=MUTED, ls=":", lw=1.3)
a2.text(6.15, 0.85, "default k = 6", color=MUTED, fontsize=9)
a2.set_xlabel("number of colours k"); a2.set_ylabel("inertia (relative to k = 1)")
a2.set_title("Elbow method: gains flatten after ~5–6 colours"); a2.legend()
save(fig, "01_convergence_elbow.png")
report["elbow_relative"] = {n: [round(v / e[0], 4) for v in e] for n, e in elbow.items()}

# 02 k-means++ vs random ---------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
cmp = {}
for i, n in enumerate(NAMES):
    pp = [kmeans(labs[n], 6, "k-means++", seed=s) for s in range(30)]
    rd = [kmeans(labs[n], 6, "random", seed=s) for s in range(30)]
    best = min(r.inertia for r in pp + rd)
    pi, ri = [r.inertia / best for r in pp], [r.inertia / best for r in rd]
    cmp[n] = {"kpp_mean_excess": float(np.mean(pi) - 1), "random_mean_excess": float(np.mean(ri) - 1),
              "kpp_worst_excess": float(max(pi) - 1), "random_worst_excess": float(max(ri) - 1),
              "kpp_iters": float(np.mean([r.iterations for r in pp])), "random_iters": float(np.mean([r.iterations for r in rd]))}
    for off, vals, col in [(-0.18, ri, "#64748b"), (0.18, pi, LINE[n])]:
        a1.scatter(np.full(30, i + off) + rng.normal(0, 0.03, 30), (np.array(vals) - 1) * 100, s=14, color=col, alpha=0.8)
    a2.bar(i - 0.18, cmp[n]["random_iters"], 0.34, color="#64748b", label="random init" if i == 0 else None)
    a2.bar(i + 0.18, cmp[n]["kpp_iters"], 0.34, color=LINE[n], label="k-means++" if i == 0 else None)
a1.set_yscale("symlog", linthresh=1); a1.set_xticks(range(3), NAMES); a1.set_ylabel("% worse than best solution (log scale)")
a1.set_title("30 runs each: grey = random init, colour = k-means++")
a2.set_xticks(range(3), NAMES); a2.set_ylabel("iterations to converge (mean of 30)")
a2.set_title("k-means++ also converges faster"); a2.legend()
save(fig, "02_kmeanspp_vs_random.png")
report["init_comparison"] = cmp

# 03 clusters in colour space -----------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, n in zip(axes, NAMES):
    X = labs[n]
    r = kmeans(X, 6, seed=0)
    pix_rgb = lab_to_rgb(X) / 255
    ax.scatter(X[:, 1], X[:, 2], c=pix_rgb, s=4, alpha=0.6)
    ax.scatter(r.centers[:, 1], r.centers[:, 2], c=lab_to_rgb(r.centers) / 255, s=320, edgecolors="white", linewidths=2, marker="o")
    ax.set_xlabel("a*  (green ↔ red)"); ax.set_ylabel("b*  (blue ↔ yellow)")
    ax.set_title(f"{n}: pixels and the 6 cluster centres")
fig.suptitle("Pixels in CIELAB colour space — big circles are the palette k-means found", weight="bold")
save(fig, "03_clusters_lab.png")

# 04 before / after ---------------------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(13, 8.4), gridspec_kw={"width_ratios": [1, 1, 0.55]})
for row, n in zip(axes, NAMES):
    res = extract_palette(imgs[n], 6)
    row[0].imshow(imgs[n]); row[0].set_title(f"{n} — original")
    row[1].imshow(res["recolored"]); row[1].set_title("recoloured with only 6 colours")
    for i, p in enumerate(res["palette"]):
        row[2].add_patch(plt.Rectangle((0, i), 0.22, 0.86, color=np.array(p["rgb"]) / 255, ec=GRID))
        row[2].text(0.28, i + 0.43, f'{p["hex"]}  {p["share"]:>4.0%}', va="center", fontsize=9.5, color=TEXT, family="monospace")
    row[2].set_xlim(0, 1); row[2].set_ylim(6, 0); row[2].set_title("palette (by share)")
    for ax in row:
        ax.axis("off")
save(fig, "04_before_after.png")
(OUT / "metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report["init_comparison"], indent=1))
