"""Pick close-up wall photos from ClimbInst to use as the app's sample walls.

"Close-up" = holds look big in the frame: the median labeled hold covers >= 0.15% of the
photo, with at least 15 holds visible. Then drop dark photos and near-duplicates (the
dataset has many shots of the same wall from slightly different spots).

Output: data/samples/NN.jpg (long side <= 2400 px), closest first.
Usage:  .venv/bin/python scripts/build_samples.py [--count 36]
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "climbinst"
OUT = ROOT / "data" / "samples"
MAX_SIDE = 2400
DUPLICATE_SIMILARITY = 0.88  # cosine similarity of color histograms


def fingerprint(img):
    """Color histogram (hue x saturation x value). Two shots of the same wall from a
    slightly different spot have nearly the same mix of colors, even though the pixels
    don't line up, so this catches duplicates a pixel comparison misses."""
    hsv = cv2.cvtColor(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return h / (np.linalg.norm(h) + 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=36)
    ap.add_argument("--min-hold-frac", type=float, default=0.0015)
    ap.add_argument("--min-holds", type=int, default=15)
    args = ap.parse_args()

    rows = []
    for split in ("train", "validation", "test"):
        for ann in (SRC / split / "annotations").glob("*.json"):
            d = json.loads(ann.read_text())
            areas = [cv2.contourArea(np.array(s["points"], np.float32))
                     for s in d["shapes"] if len(s["points"]) >= 3]
            if len(areas) < args.min_holds:
                continue
            frac = float(np.median(areas)) / (d["imageWidth"] * d["imageHeight"])
            if frac >= args.min_hold_frac:
                img = next((SRC / split / "images").glob(ann.stem + ".*"), None)
                if img:
                    rows.append((frac, img))
    rows.sort(key=lambda r: -r[0])

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    kept, prints, dark, dupes = [], [], 0, 0
    for frac, path in rows:
        img = cv2.imread(str(path))
        if img is None:
            continue
        lab_l = cv2.cvtColor(cv2.resize(img, (200, 200)), cv2.COLOR_BGR2LAB)[..., 0]
        if np.median(lab_l) < 30:          # too dark to see holds well
            dark += 1
            continue
        fp = fingerprint(img)
        if any(float(fp @ q) > DUPLICATE_SIMILARITY for q in prints):
            dupes += 1
            continue
        prints.append(fp)
        h, w = img.shape[:2]
        scale = MAX_SIDE / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        name = f"{len(kept) + 1:02d}.jpg"
        cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        kept.append({"file": name, "source": str(path.relative_to(ROOT)), "median_hold_frac": frac})
        if len(kept) >= args.count:
            break

    (OUT / "sources.json").write_text(json.dumps(
        {"license": "CC BY-NC-SA 4.0 (ClimbInst), non-commercial use only", "photos": kept}, indent=1))
    print(f"{len(rows)} close-up candidates -> kept {len(kept)} "
          f"(skipped {dark} dark, {dupes} near-duplicates) in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
