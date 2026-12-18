"""Audit the independent test set: counts, duplicates, quality and privacy.

Usage:
    python src/audit_dataset.py --root dataset/test --out results/dataset_audit.csv

Checks per image:
  * readable / format / size
  * MD5 (exact duplicates) and 64-bit difference hash (near-duplicates)
  * sharpness (variance of the Laplacian; low = blurry)
  * mean brightness (very dark / very bright)
  * EXIF GPS and camera metadata (privacy)
"""
import argparse
import hashlib
import os
from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GPS_TAG = 34853  # EXIF GPSInfo


def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def laplacian_var(img):
    g = np.asarray(img.convert("L").resize((512, 512)), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def audit(root):
    rows = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            p = os.path.join(cdir, f)
            if os.path.splitext(f)[1].lower() not in IMG_EXT:
                continue
            r = {"path": os.path.relpath(p, root), "class": cls, "file": f}
            with open(p, "rb") as fh:
                r["md5"] = hashlib.md5(fh.read()).hexdigest()
            try:
                im = Image.open(p)
                exif = im.getexif()
                r["format"] = im.format
                r["has_gps"] = GPS_TAG in exif and len(exif.get_ifd(GPS_TAG)) > 0
                r["camera"] = str(exif.get(272, ""))  # Model
                im = ImageOps.exif_transpose(im).convert("RGB")
                r["width"], r["height"] = im.size
                r["dhash"] = dhash(im)
                r["sharpness"] = round(laplacian_var(im), 1)
                r["brightness"] = round(float(np.asarray(im.convert("L")).mean()), 1)
                r["readable"] = True
            except Exception as e:  # corrupted file
                r["readable"] = False
                r["error"] = str(e)
            rows.append(r)
    return pd.DataFrame(rows)


def near_duplicates(df, max_bits=6):
    pairs = []
    ok = df[df["readable"]].reset_index(drop=True)
    for i, j in combinations(range(len(ok)), 2):
        d = bin(ok.loc[i, "dhash"] ^ ok.loc[j, "dhash"]).count("1")
        if d <= max_bits:
            pairs.append((ok.loc[i, "path"], ok.loc[j, "path"], d))
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/test")
    ap.add_argument("--out", default="results/dataset_audit.csv")
    a = ap.parse_args()
    df = audit(a.root)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.drop(columns=["dhash"]).to_csv(a.out, index=False)
    print("Images per class:\n", df["class"].value_counts().sort_index().to_string())
    print("Total:", len(df), "| unreadable:", int((~df["readable"]).sum()))
    ex = df[df.duplicated("md5", keep=False)]
    print("Exact duplicates:", len(ex))
    if len(ex):
        print(ex[["path", "md5"]].to_string(index=False))
    nd = near_duplicates(df)
    print("Near-duplicate pairs (dHash distance <= 6):", len(nd))
    for p in nd:
        print("  ", p)
    print("Images with GPS EXIF:", int(df["has_gps"].sum()))
    print("Blurriest 5:\n", df.nsmallest(5, "sharpness")[["path", "sharpness"]].to_string(index=False))
    print("Darkest 5:\n", df.nsmallest(5, "brightness")[["path", "brightness"]].to_string(index=False))
    print("Size range:", df["width"].min(), "x", df["height"].min(), "to", df["width"].max(), "x", df["height"].max())
