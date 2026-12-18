"""Check that no test photo (or a near copy) is in the training or validation data.

    python src/check_leakage.py

Compares MD5 (exact copies) and a 64-bit difference hash (near copies:
resized, recompressed) between data/train + data/val and dataset/test.
Also checks that train and val do not share images.
"""
import hashlib
import sys
from itertools import product
from pathlib import Path

from PIL import Image, ImageOps

from audit_dataset import dhash
from config import TEST_DIR, TRAIN_DIR, VAL_DIR

EXT = {".jpg", ".jpeg", ".png"}


def hashes(root):
    out = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in EXT:
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            out[str(p)] = (md5, dhash(ImageOps.exif_transpose(Image.open(p)).convert("RGB")))
    return out


def compare(a, b, name, max_bits=4):
    md5_b = {v[0] for v in b.values()}
    exact = [k for k, v in a.items() if v[0] in md5_b]
    near = [(ka, kb) for (ka, va), (kb, vb) in product(a.items(), b.items())
            if bin(va[1] ^ vb[1]).count("1") <= max_bits]
    print(f"{name}: exact copies={len(exact)}  near copies={len(near)}")
    for x in exact[:10]:
        print("   exact:", x)
    for x in near[:10]:
        print("   near: ", x)
    return len(exact) + len(near)


if __name__ == "__main__":
    tr, va, te = hashes(TRAIN_DIR), hashes(VAL_DIR), hashes(TEST_DIR)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")
    n = compare(tr, te, "train vs test") + compare(va, te, "val vs test") + compare(tr, va, "train vs val")
    print("No leakage found." if n == 0 else "Possible leakage - inspect and remove the listed files "
          "from data/train or data/val (never from the test set).")
    sys.exit(0 if n == 0 else 1)
