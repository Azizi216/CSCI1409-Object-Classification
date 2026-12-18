"""Combine the per-seed test metrics into mean +/- standard deviation and make plots.

    python src/aggregate.py

Writes results/summary.csv, results/summary.md, results/plots/loss_<exp>.png
and results/plots/macro_f1_comparison.png.
Standard deviation is the sample std (ddof=1) over the 3 seeds.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import EXPERIMENTS, RESULTS_DIR

LABELS = {"cnn_aug": "CNN scratch (aug)", "cnn_noaug": "CNN scratch (no aug)",
          "resnet18_ft": "ResNet18 fine-tuned", "resnet18_frozen": "ResNet18 frozen"}


def load_metrics():
    rows = []
    for p in sorted((RESULTS_DIR / "metrics").glob("*.json")):
        m = json.load(open(p))
        rows.append({k: m[k] for k in ["run_id", "experiment", "seed", "accuracy",
                                       "macro_precision", "macro_recall", "macro_f1"]})
    return pd.DataFrame(rows)


def summarise(df):
    expected = {42, 123, 2026}
    missing = []
    for exp in EXPERIMENTS:
        rows = df[df["experiment"] == exp]
        got = set(rows["seed"].astype(int).tolist())
        if got != expected:
            missing.append(f"{exp}: have seeds {sorted(got)}, need {sorted(expected)}")
    if missing:
        raise SystemExit("Cannot report the required mean ± std until all 12 runs have metrics:\\n  " + "\\n  ".join(missing))
    g = df.groupby("experiment")
    out = pd.DataFrame({
        "n_seeds": g.size(),
        "seeds": g["seed"].apply(lambda s: ",".join(map(str, sorted(s)))),
        "acc_mean": g["accuracy"].mean(), "acc_std": g["accuracy"].std(ddof=1),
        "macro_f1_mean": g["macro_f1"].mean(), "macro_f1_std": g["macro_f1"].std(ddof=1),
    }).reindex([e for e in EXPERIMENTS if e in g.groups])
    out.to_csv(RESULTS_DIR / "summary.csv", float_format="%.4f")
    lines = ["| Model | Seeds | Accuracy (mean ± std) | Macro-F1 (mean ± std) |", "|---|---|---|---|"]
    for e, r in out.iterrows():
        lines.append(f"| {LABELS.get(e, e)} | {r.seeds} | {r.acc_mean:.3f} ± {r.acc_std:.3f} "
                     f"| {r.macro_f1_mean:.3f} ± {r.macro_f1_std:.3f} |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def plot_losses():
    (RESULTS_DIR / "plots").mkdir(parents=True, exist_ok=True)
    for exp in EXPERIMENTS:
        files = sorted((RESULTS_DIR / "history").glob(f"{exp}_seed*.csv"))
        if not files:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for i, f in enumerate(files):
            h = pd.read_csv(f)
            seed = f.stem.split("seed")[-1]
            c = f"C{i}"
            ax.plot(h.epoch, h.train_loss, color=c, ls="-", label=f"train (seed {seed})")
            ax.plot(h.epoch, h.val_loss, color=c, ls="--", label=f"val (seed {seed})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(LABELS.get(exp, exp), fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "plots" / f"loss_{exp}.png", dpi=150)
        plt.close(fig)


def plot_comparison(summary):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = [LABELS.get(e, e) for e in summary.index]
    ax.bar(names, summary.macro_f1_mean, yerr=summary.macro_f1_std.fillna(0), capsize=5, color="#4C72B0")
    ax.set_ylabel("Test macro-F1 (mean ± std, 3 seeds)")
    ax.set_ylim(0, 1)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "plots" / "macro_f1_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load_metrics()
    if df.empty:
        raise SystemExit("No results/metrics/*.json yet - run evaluate.py first.")
    s = summarise(df)
    plot_losses()
    plot_comparison(s)
