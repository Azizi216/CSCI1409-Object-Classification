"""Evaluate trained checkpoints on the frozen test set.

    python src/evaluate.py --all              # every weights/*.pt
    python src/evaluate.py --run resnet18_ft_seed42

For each run it saves:
    results/predictions/<run>.csv        path, true label, predicted label, 4 class probabilities
    results/metrics/<run>.json           accuracy, macro precision/recall/F1, per-class report
    results/confusion_matrices/<run>.png
    results/reports/<run>.txt            sklearn classification report
and writes test accuracy / macro-F1 into experiment_log.csv.
"""
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from config import CLASSES, LOG_PATH, RESULTS_DIR, TEST_DIR, WEIGHTS_DIR
from data import get_transform, image_folder, make_loader
from make_test_manifest import verify
from models import build_model
from utils import get_device, log_run


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_dataset(model, ds, device, batch_size=64):
    dl = make_loader(ds, batch_size, False, seed=0)
    probs = []
    for x, _ in dl:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
    return torch.cat(probs).numpy()


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_run(run_id, device, test_dir=TEST_DIR):
    model, ckpt = load_checkpoint(WEIGHTS_DIR / f"{run_id}.pt", device)
    ds = image_folder(test_dir, get_transform(train=False, augment=False))
    probs = predict_dataset(model, ds, device)
    y_true = np.array(ds.targets)
    y_pred = probs.argmax(1)

    for d in ["predictions", "metrics", "confusion_matrices", "reports"]:
        (RESULTS_DIR / d).mkdir(parents=True, exist_ok=True)

    pred = pd.DataFrame({
        "path": [str(p).split(str(test_dir))[-1].lstrip("/\\") for p, _ in ds.samples],
        "true": [CLASSES[i] for i in y_true],
        "pred": [CLASSES[i] for i in y_pred],
        "correct": y_true == y_pred,
        "confidence": probs.max(1).round(4),
    })
    for i, c in enumerate(CLASSES):
        pred[f"p_{c}"] = probs[:, i].round(4)
    pred.to_csv(RESULTS_DIR / "predictions" / f"{run_id}.csv", index=False)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    metrics = dict(run_id=run_id, experiment=ckpt["experiment"], seed=ckpt["seed"],
                   best_epoch=ckpt["epoch"], n_test=int(len(y_true)),
                   accuracy=accuracy_score(y_true, y_pred), macro_precision=p,
                   macro_recall=r, macro_f1=f1, confusion_matrix=cm.tolist(),
                   per_class=classification_report(y_true, y_pred, target_names=CLASSES,
                                                   output_dict=True, zero_division=0))
    with open(RESULTS_DIR / "metrics" / f"{run_id}.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(RESULTS_DIR / "reports" / f"{run_id}.txt", "w") as fh:
        fh.write(classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0))
    plot_cm(cm, f"{run_id}\nacc={metrics['accuracy']:.3f}  macro-F1={f1:.3f}",
            RESULTS_DIR / "confusion_matrices" / f"{run_id}.png")
    log_run(LOG_PATH, dict(run_id=run_id, test_accuracy=round(metrics["accuracy"], 4),
                           test_macro_f1=round(f1, 4)))
    print(f"{run_id}: test acc {metrics['accuracy']:.4f}  macro-F1 {f1:.4f}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run id, e.g. resnet18_ft_seed42")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-verify", action="store_true", help="only for smoke tests")
    a = ap.parse_args()
    if not a.skip_verify and not verify():
        sys.exit("Refusing to evaluate: test set does not match the committed manifest.")
    device = get_device()
    runs = sorted(p.stem for p in WEIGHTS_DIR.glob("*.pt")) if a.all else [a.run]
    for run in runs:
        evaluate_run(run, device)
