"""Train one experiment with one seed.

    python src/train.py --exp resnet18_ft --seed 42

Model selection uses the VALIDATION set only. The test set is never loaded here.
Outputs:
    weights/<run_id>.pt                 best checkpoint (highest validation macro-F1)
    results/history/<run_id>.csv        per-epoch train/val loss, accuracy, macro-F1, lr
    experiment_log.csv                  one row per run (failed runs included)
"""
import argparse
import time
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from config import EXPERIMENTS, LOG_PATH, RESULTS_DIR, TRAIN_DIR, VAL_DIR, WEIGHTS_DIR
from data import get_transform, image_folder, make_loader
from models import build_model, count_params
from utils import archive_previous, get_device, log_run, now, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, max_batches=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()   # backpropagation
                    scaler.step(optimizer)          # Adam update
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * x.size(0)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
    n = len(y_true)
    return (total_loss / n, float(np.mean(np.array(y_true) == np.array(y_pred))),
            f1_score(y_true, y_pred, average="macro", zero_division=0))


def train(exp, seed, pretrained=True, epochs=None, max_batches=None, num_workers=2,
          train_dir=TRAIN_DIR, val_dir=VAL_DIR, notes=""):
    cfg = dict(EXPERIMENTS[exp])
    if epochs:
        cfg["epochs"] = epochs
    run_id = f"{exp}_seed{seed}"
    device = get_device()
    set_seed(seed)

    row = dict(run_id=run_id, date=now(), experiment=exp, model=cfg["model"],
               augmentation=cfg["augment"], seed=seed, pretrained=pretrained if cfg["model"] != "cnn" else False,
               lr=cfg["lr"], batch_size=cfg["batch_size"], max_epochs=cfg["epochs"],
               status="running", notes=notes)
    archive_previous(LOG_PATH, run_id)
    log_run(LOG_PATH, row)
    t0 = time.time()
    try:
        if not train_dir.exists() or not val_dir.exists():
            raise FileNotFoundError(
                f"Training/validation folders are missing: train={train_dir}, val={val_dir}. "
                "Run src/prepare_training_data.py first."
            )
        train_ds = image_folder(train_dir, get_transform(train=True, augment=cfg["augment"]))
        val_ds = image_folder(val_dir, get_transform(train=False, augment=False))
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError(f"Empty split: train={len(train_ds)}, val={len(val_ds)}")
        train_dl = make_loader(train_ds, cfg["batch_size"], True, seed, num_workers)
        val_dl = make_loader(val_ds, cfg["batch_size"], False, seed, num_workers)

        model = build_model(cfg["model"], pretrained=pretrained).to(device)
        total, trainable = count_params(model)
        print(f"[{run_id}] device={device} params total={total:,} trainable={trainable:,} "
              f"train={len(train_ds)} val={len(val_ds)}")

        criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
        params = [p for p in model.parameters() if p.requires_grad]  # frozen layers excluded
        optimizer = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg["lr_factor"], patience=cfg["lr_patience"])
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        WEIGHTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "history").mkdir(parents=True, exist_ok=True)
        history, best_f1, best_epoch, best_val_loss, bad_epochs = [], -1.0, 0, None, 0

        for epoch in range(1, cfg["epochs"] + 1):
            tr = run_epoch(model, train_dl, criterion, device, optimizer, scaler, max_batches)
            va = run_epoch(model, val_dl, criterion, device, max_batches=max_batches)
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step(va[0])
            history.append(dict(epoch=epoch, train_loss=tr[0], train_acc=tr[1], train_macro_f1=tr[2],
                                val_loss=va[0], val_acc=va[1], val_macro_f1=va[2], lr=lr))
            pd.DataFrame(history).to_csv(RESULTS_DIR / "history" / f"{run_id}.csv", index=False)
            print(f"[{run_id}] ep {epoch:02d} train loss {tr[0]:.4f} acc {tr[1]:.3f} | "
                  f"val loss {va[0]:.4f} acc {va[1]:.3f} F1 {va[2]:.3f} | lr {lr:.1e}")

            if va[2] > best_f1:   # checkpoint on validation macro-F1
                best_f1, best_epoch, best_val_loss, bad_epochs = va[2], epoch, va[0], 0
                torch.save({"state_dict": model.state_dict(), "model": cfg["model"],
                            "experiment": exp, "seed": seed, "epoch": epoch,
                            "val_macro_f1": va[2]}, WEIGHTS_DIR / f"{run_id}.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= cfg["early_stop"]:
                    print(f"[{run_id}] early stopping at epoch {epoch} (best epoch {best_epoch})")
                    break

        row.update(epochs_run=epoch, best_epoch=best_epoch, best_val_loss=round(best_val_loss, 4),
                   best_val_macro_f1=round(best_f1, 4), status="completed",
                   train_minutes=round((time.time() - t0) / 60, 1))
        log_run(LOG_PATH, row)
        return run_id
    except Exception as e:
        row.update(status="failed", notes=f"{notes} | {type(e).__name__}: {e}".strip(" |"),
                   train_minutes=round((time.time() - t0) / 60, 1))
        log_run(LOG_PATH, row)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs")
    ap.add_argument("--no-pretrained", action="store_true", help="only for smoke tests")
    ap.add_argument("--max-batches", type=int, default=None, help="only for smoke tests")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    train(a.exp, a.seed, pretrained=not a.no_pretrained, epochs=a.epochs,
          max_batches=a.max_batches, num_workers=a.workers, notes=a.notes)
