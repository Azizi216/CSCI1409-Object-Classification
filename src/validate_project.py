"""Pre-flight checks. Does not modify or remove any image.

Run:
    python src/validate_project.py
    python src/validate_project.py --allow-under-150   # audit only; NOT submission-ready
"""
import argparse
from pathlib import Path
from PIL import Image, ImageOps
from config import CLASSES, TEST_DIR

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main(allow_under_150=False):
    counts = {}
    errors = []
    for cls in CLASSES:
        folder = TEST_DIR / cls
        if not folder.is_dir():
            errors.append(f"Missing class folder: {folder}")
            counts[cls] = 0
            continue
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT]
        counts[cls] = len(files)
        for p in files:
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception as e:
                errors.append(f"Unreadable image {p}: {e}")
    total = sum(counts.values())
    print("Independent test-set counts:", counts)
    print("Total:", total)
    if total < 150 and not allow_under_150:
        errors.append(f"Test set has {total} images; at least 150 original smartphone photographs are required (need {150-total} more).")
    if min(counts.values(), default=0) == 0:
        errors.append("Every class must contain at least one image.")
    if errors:
        print("\\nPRE-FLIGHT FAILED:")
        for e in errors: print("-", e)
        raise SystemExit(1)
    print("Pre-flight passed. This checks file integrity and counts, not manual label correctness, originality, or privacy.")
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-under-150", action="store_true")
    main(ap.parse_args().allow_under_150)
