"""Freeze the test set: write (or verify) a SHA-256 hash for every test image.

    python src/make_test_manifest.py            # create dataset/test_manifest.csv
    python src/make_test_manifest.py --verify   # fail if any test image changed

Create the manifest once, commit it together with dataset/test/ BEFORE any
training, and tag the commit (git tag test-set-frozen). evaluate.py refuses
to run if the images no longer match the manifest.
"""
import argparse
import csv
import hashlib
import sys

from config import CLASSES, TEST_DIR, TEST_MANIFEST

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan():
    rows = []
    for cls in CLASSES:
        for p in sorted((TEST_DIR / cls).iterdir()):
            if p.suffix.lower() in IMG_EXT:
                rows.append({"path": f"{cls}/{p.name}", "label": cls, "sha256": sha256(p)})
    return rows


def verify():
    with open(TEST_MANIFEST, newline="") as f:
        expected = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    actual = {r["path"]: r["sha256"] for r in scan()}
    problems = [f"missing: {p}" for p in expected if p not in actual]
    problems += [f"added: {p}" for p in actual if p not in expected]
    problems += [f"modified: {p}" for p in expected if p in actual and actual[p] != expected[p]]
    if problems:
        print("TEST SET CHANGED - evaluation is not valid:\n  " + "\n  ".join(problems))
        return False
    print(f"Test set verified: {len(actual)} images match {TEST_MANIFEST.name}")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        sys.exit(0 if verify() else 1)
    rows = scan()
    if len(rows) < 150:
        raise SystemExit(
            f"Refusing to freeze {len(rows)} test images: at least 150 eligible original smartphone photos are required. "
            "Add and visually verify more photos first."
        )
    with open(TEST_MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "sha256"])
        w.writeheader()
        w.writerows(rows)
    counts = {c: sum(r["label"] == c for r in rows) for c in CLASSES}
    print(f"Wrote {len(rows)} entries to {TEST_MANIFEST}: {counts}")
    if len(rows) < 150:
        print("WARNING: fewer than 150 test images - the project requires at least 150.")
