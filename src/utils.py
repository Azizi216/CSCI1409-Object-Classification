"""Reproducibility helpers and the experiment log."""
import csv
import os
import random
from datetime import datetime

import numpy as np
import torch

LOG_COLUMNS = [
    "run_id", "date", "experiment", "model", "augmentation", "seed", "pretrained",
    "lr", "batch_size", "max_epochs", "epochs_run", "best_epoch", "best_val_loss",
    "best_val_macro_f1", "test_accuracy", "test_macro_f1", "train_minutes",
    "status", "notes",
]


def set_seed(seed: int):
    """Fix every source of randomness we control (Python, NumPy, PyTorch CPU+GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Deterministic cuDNN: slightly slower, but the same seed gives the same run.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Give each DataLoader worker a reproducible seed (affects augmentation)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _read_log(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_log(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LOG_COLUMNS})


def archive_previous(path, run_id):
    """Before re-running a run_id, keep the old attempt in the log under a new name.

    This way every attempt - including failed and interrupted ones - stays recorded.
    """
    rows = _read_log(path)
    n_old = sum(r["run_id"].startswith(run_id + "_attempt") for r in rows)
    for r in rows:
        if r["run_id"] == run_id:
            r["run_id"] = f"{run_id}_attempt{n_old + 1}"
            r["status"] = f"{r['status']} (superseded)"
    _write_log(path, rows)


def log_run(path, row: dict):
    """Add a run, or update it if run_id already exists. Failed runs are kept."""
    rows = _read_log(path)
    for r in rows:
        if r["run_id"] == row["run_id"]:
            r.update({k: v for k, v in row.items() if v is not None})
            break
    else:
        rows.append(row)
    _write_log(path, rows)
