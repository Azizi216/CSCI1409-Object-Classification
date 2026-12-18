"""Remove EXIF metadata (GPS location, phone model, time) from new photos.

    python src/strip_metadata.py --src new_photos/ --dst dataset/test/laptop/

Run this on NEW photos before they are added to dataset/test (i.e. before the
manifest is created). The rotation stored in EXIF is applied to the pixels first,
so the image still looks upright. Saved as JPEG quality 95.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--prefix", default="")
a = ap.parse_args()
dst = Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)
for i, p in enumerate(sorted(Path(a.src).iterdir())):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    out = dst / f"{a.prefix}{p.stem}.jpg"
    img.save(out, "JPEG", quality=95)  # no exif= argument -> metadata dropped
    print("saved", out)
