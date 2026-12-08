# Paletta — AI colour palette extractor (k-means from scratch)

Upload any image and Paletta finds its dominant colours using **k-means clustering written from scratch in NumPy**. You get hex codes, how much of the image each colour covers, a preview of the image redrawn using only those colours, and ready-to-paste CSS variables.

![GUI](outputs/05_gui_sunset.png)

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload      # → http://127.0.0.1:8000
python scripts/evaluate.py         # regenerates the charts in outputs/
pytest -q                          # 4 tests
```

Drag in an image, or try one of the three built-in samples. Move the slider to choose 2–12 colours, and click any swatch to copy its hex code.

## How it works

1. **Shrink and sample.** The image is resized to at most 640 px, and 12,000 random pixels are used to fit the model. Using all pixels would be slower but give the same palette.
2. **Convert to CIELAB colour space.** In RGB, mathematical distance doesn't match how different two colours *look*. In CIELAB it roughly does, so clusters follow human colour perception.
3. **k-means++ initialisation.** The first centre is a random pixel. Each next centre is picked with probability proportional to its squared distance from the nearest existing centre, so the starting points are spread out.
4. **Lloyd's iterations.** Assign each pixel to its nearest centre, move each centre to the mean of its pixels, and repeat until the centres stop moving (`tol = 1e-4`).
5. **Output.** Every pixel is labelled with its nearest centre. That gives each colour's share of the image and the recoloured preview.

It takes **about 0.07–0.12 s per image** on a CPU and converges in 2–12 iterations.

## Results ("training" outputs)

![convergence and elbow](outputs/01_convergence_elbow.png)
**Convergence and choosing k.** Inertia (total distance from each pixel to its centre) drops in a few iterations and never goes up; a test checks this. The elbow curve flattens after about 5–6 colours, which is why the default is k = 6.

![k-means++ vs random](outputs/02_kmeanspp_vs_random.png)
**k-means++ vs random starting points** (30 runs each; % worse than the best solution found):

| Image | Random start (mean) | k-means++ (mean) | Iterations, random → k-means++ |
|---|---|---|---|
| Sunset | 14.8% | 15.9% | 12.5 → 9.6 |
| Forest | 390% | 18.9% | 12.0 → 6.5 |
| City at night | **2,148%** | **1.6%** | 7.1 → 4.9 |

* **k-means++ matters most when small colours are important.** In the city image the neon windows are only about 2% of the pixels each. Random starting points usually miss them completely, leading to wildly worse palettes.
* **On smooth gradients it makes no difference.** On the sunset image random starts were actually slightly better on average, so the claim is "much better when it matters", not "always better".
* **It also converges faster on every image**, needing 23–46% fewer iterations.

![clusters](outputs/03_clusters_lab.png)
![before and after](outputs/04_before_after.png)

## Limitations

* **Large areas dominate the palette.** In the city image, 3 of the 6 colours are nearly identical dark navies, because the sky covers 95% of the pixels. Plain k-means minimises pixel error, which isn't the same as finding *visually distinct* colours. A fix would be to merge centres that are very close in CIELAB (ΔE < 10), or to weight pixels by saturation.
* **The result depends slightly on the random sample.** With a fixed seed it is reproducible, but a different seed can shift small colours slightly.
* **The samples are synthetic.** The three built-in images are drawn by code so the repo needs no downloads. Real photos work too.

## Project layout

```
paletta/kmeans.py    k-means, k-means++, RGB↔CIELAB, extract_palette()
app/                 FastAPI server + static/index.html GUI
scripts/             make_samples.py (draws the sample images), evaluate.py (charts)
samples/             sunset.png, forest.png, city.png
outputs/             charts, GUI screenshots, metrics.json
tests/               clustering correctness, colour-space round trip, palette shares
```

MIT License
