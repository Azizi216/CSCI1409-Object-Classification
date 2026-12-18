"""Collect misclassified test photos for manual error analysis.

    python src/error_analysis.py --run resnet18_ft_seed42 --run cnn_aug_seed42

Creates
    results/error_analysis.csv        one row per error, with an EMPTY `error_category`
                                      column that YOU fill in after looking at each photo
    results/plots/errors_<run>.png    gallery: photo, true label, prediction, confidence

Allowed categories: lighting, camera_angle, background, similar_class, incorrect_label
(add `other` only if none fits). The `hint` column is an automatic suggestion from
brightness/sharpness only - it is NOT the final category.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import ImageOps

from config import RESULTS_DIR, TEST_DIR
from data import load_rgb


def hint(img):
    g = np.asarray(ImageOps.grayscale(img).resize((256, 256)), dtype=np.float32)
    b = g.mean()
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]).var()
    tags = []
    if b < 80:
        tags.append("dark")
    if b > 200:
        tags.append("overexposed")
    if lap < 60:
        tags.append("blurry")
    return round(float(b), 1), round(float(lap), 1), ",".join(tags) or "-"


def gallery(df, path, max_n=20):
    df = df.head(max_n)
    n = len(df)
    cols = 5
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.8))
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.array(axes).ravel(), df.iterrows()):
        img = load_rgb(TEST_DIR / r.path)
        img.thumbnail((300, 300))
        ax.imshow(img)
        ax.set_title(f"true: {r.true}\npred: {r.pred} ({r.confidence:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    a = ap.parse_args()
    out = []
    for run in a.run:
        p = pd.read_csv(RESULTS_DIR / "predictions" / f"{run}.csv")
        wrong = p[~p.correct].sort_values("confidence", ascending=False).copy()
        wrong.insert(0, "run_id", run)
        stats = [hint(load_rgb(TEST_DIR / q)) for q in wrong.path]
        wrong["brightness"] = [s[0] for s in stats]
        wrong["sharpness"] = [s[1] for s in stats]
        wrong["hint"] = [s[2] for s in stats]
        wrong["error_category"] = ""
        wrong["notes"] = ""
        (RESULTS_DIR / "plots").mkdir(parents=True, exist_ok=True)
        gallery(wrong, RESULTS_DIR / "plots" / f"errors_{run}.png")
        print(f"{run}: {len(wrong)} errors")
        out.append(wrong)
    df = pd.concat(out)
    df.to_csv(RESULTS_DIR / "error_analysis.csv", index=False)
    print(f"Saved {len(df)} rows to results/error_analysis.csv - now fill in `error_category`.")
    if len(df) < 10:
        print("Fewer than 10 errors in these runs: add another run (e.g. cnn_noaug_seed42) "
              "so you can analyse at least ten.")
