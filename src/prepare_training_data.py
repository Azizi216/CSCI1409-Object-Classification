"""Build the TRAINING and VALIDATION sets from Open Images V7 (legal, public, documented).

    python src/prepare_training_data.py --per-class 600

Source: Open Images Dataset V7 (Google). Annotations: CC BY 4.0. Images are listed
by Open Images as CC BY 2.0 (Flickr); each image's ID is saved in data/sources.csv so
its original author/licence can be looked up. Downloaded with FiftyOne's dataset zoo.

Class mapping (Open Images label -> our class):
    Book -> book | Coffee cup, Mug -> cup | Laptop -> laptop | Pen -> pen

Rules applied to every image (documented in dataset/DATASET_CARD.md):
  1. keep only images that contain exactly ONE of our four classes (avoids two-label images)
  2. ignore boxes flagged IsGroupOf (a crowd of objects) or IsDepiction (a drawing/photo of the object)
  3. take the largest remaining box; it must cover >= 2% of the image
  4. crop it with a 10% margin, resize so the longer side is 320 px, save as JPEG
  5. split per class into 85% train / 15% validation with a FIXED split seed (2026),
     one crop per source image, so the same photo can never be in both sets
The test set (dataset/test, your own phone photos) is never touched by this script.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

from PIL import Image

from config import CLASSES, DATA_DIR

OI_TO_OURS = {"Book": "book", "Coffee cup": "cup", "Mug": "cup", "Laptop": "laptop", "Pen": "pen"}
SPLIT_SEED = 2026
VAL_FRACTION = 0.15
MIN_AREA = 0.02
MARGIN = 0.10
MAX_SIDE = 320


def _flag(det, name):
    try:
        return bool(det[name])
    except Exception:
        return bool(getattr(det, name, False) or False)


def crop_largest(sample, field="ground_truth"):
    dets = sample[field].detections if sample[field] is not None else []
    dets = [d for d in dets if d.label in OI_TO_OURS]
    ours = {OI_TO_OURS[d.label] for d in dets}
    if len(ours) != 1:
        return None, None                      # rule 1
    dets = [d for d in dets if not _flag(d, "IsGroupOf") and not _flag(d, "IsDepiction")]  # rule 2
    if not dets:
        return None, None
    d = max(dets, key=lambda d: d.bounding_box[2] * d.bounding_box[3])
    x, y, w, h = d.bounding_box               # relative coordinates [0, 1]
    if w * h < MIN_AREA:                       # rule 3
        return None, None
    img = Image.open(sample.filepath).convert("RGB")
    W, H = img.size
    x0, y0 = max(0, (x - MARGIN * w) * W), max(0, (y - MARGIN * h) * H)
    x1, y1 = min(W, (x + w + MARGIN * w) * W), min(H, (y + h + MARGIN * h) * H)
    crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
    crop.thumbnail((MAX_SIDE, MAX_SIDE))      # rule 4
    return ours.pop(), (crop, d.label)


def main(per_class, download_per_label, out_dir):
    import fiftyone.zoo as foz              # imported here so other scripts do not need fiftyone

    staging = out_dir / "all"
    for c in CLASSES:
        (staging / c).mkdir(parents=True, exist_ok=True)
    sources, seen = [], set()
    for oi_label in OI_TO_OURS:
        ds = foz.load_zoo_dataset(
            "open-images-v7", split="train", label_types=["detections"], classes=[oi_label],
            only_matching=False, max_samples=download_per_label, shuffle=True, seed=SPLIT_SEED,
            dataset_name=f"oi7-{oi_label.replace(' ', '-')}-{download_per_label}")
        kept = 0
        for s in ds.iter_samples(progress=True):
            image_id = Path(s.filepath).stem
            if image_id in seen:
                continue
            cls, res = crop_largest(s)
            if res is None:
                continue
            crop, label = res
            crop.save(staging / cls / f"{image_id}.jpg", quality=92)
            seen.add(image_id)
            sources.append(dict(image_id=image_id, open_images_label=label, our_class=cls,
                                split="", licence="CC BY 2.0 (Open Images image licence); author via image_id in Open Images metadata"))
            kept += 1
        print(f"{oi_label}: kept {kept} crops")

    # balance classes, then split train/val with a fixed seed
    rng = random.Random(SPLIT_SEED)
    for split in ["train", "val"]:
        shutil.rmtree(out_dir / split, ignore_errors=True)
    by_cls = {c: [r for r in sources if r["our_class"] == c] for c in CLASSES}
    available = {c: len(v) for c, v in by_cls.items()}
    n = min(per_class, *available.values())
    if n < 2:
        raise RuntimeError(
            "Not enough valid Open Images crops to create train/validation splits. "
            f"Available per class: {available}. Increase --download-per-label or inspect filters."
        )
    print(f"Using {n} images per class ({available} available)")
    final = []
    for c, rows in by_cls.items():
        rng.shuffle(rows)
        rows = rows[:n]
        n_val = round(VAL_FRACTION * n)
        for i, r in enumerate(rows):
            r["split"] = "val" if i < n_val else "train"
            dst = out_dir / r["split"] / c
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(staging / c / f"{r['image_id']}.jpg", dst)
            final.append(r)
    with open(out_dir / "sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(final[0]))
        w.writeheader()
        w.writerows(final)
    for split in ["train", "val"]:
        print(split, {c: len(list((out_dir / split / c).glob("*.jpg"))) for c in CLASSES})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=600, help="images per class after balancing")
    ap.add_argument("--download-per-label", type=int, default=1200,
                    help="images to download per Open Images label (many are filtered out)")
    ap.add_argument("--out", default=str(DATA_DIR))
    a = ap.parse_args()
    main(a.per_class, a.download_per_label, Path(a.out))
