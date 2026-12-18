"""Central configuration: classes, paths and the experiment grid.

Every hyperparameter used in the project lives here so the report,
the experiment log and the code always agree.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ImageFolder sorts class folders alphabetically -> this order is the label index.
CLASSES = ["book", "cup", "laptop", "pen"]
NUM_CLASSES = len(CLASSES)

DATA_DIR = ROOT / "data"                 # training/validation data (generated from Open Images; not committed)
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = ROOT / "dataset" / "test"     # frozen independent test set (committed)
TEST_MANIFEST = ROOT / "dataset" / "test_manifest.csv"

WEIGHTS_DIR = ROOT / "weights"
RESULTS_DIR = ROOT / "results"
LOG_PATH = ROOT / "experiment_log.csv"

IMG_SIZE = 224
# ImageNet statistics. Used for ALL models so the only difference between
# the scratch CNN and ResNet18 is the architecture / initialisation.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SEEDS = [42, 123, 2026]

# Shared defaults
BASE = dict(
    batch_size=32,
    weight_decay=1e-4,       # L2 regularisation through Adam's weight_decay
    scheduler="plateau",     # ReduceLROnPlateau on validation loss
    lr_factor=0.5,
    lr_patience=3,
    label_smoothing=0.0,
)

# The experiment grid. "cnn_aug" is the CNN baseline.
EXPERIMENTS = {
    "cnn_aug": dict(BASE, model="cnn", augment=True, lr=1e-3, epochs=30, early_stop=8),
    "cnn_noaug": dict(BASE, model="cnn", augment=False, lr=1e-3, epochs=30, early_stop=8),
    "resnet18_ft": dict(BASE, model="resnet18_ft", augment=True, lr=1e-4, epochs=15, early_stop=5),
    "resnet18_frozen": dict(BASE, model="resnet18_frozen", augment=True, lr=1e-3, epochs=15, early_stop=5),
}
