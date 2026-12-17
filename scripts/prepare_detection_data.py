"""Convert ClimbInst (Labelme JSON polygons) into a YOLO segmentation dataset.

- One class: "hold" (holds and volumes together, as ClimbInst labels them).
- Images are downscaled so the long side is <= MAX_SIDE (saves disk + training time).
- Leak guard: ClimbInst contains photos from the Kaggle gym set. Any image that is a
  near-duplicate of one of our Kaggle benchmark photos (data/raw/gym_holds/bh/*.jpg)
  is dropped, so the end-to-end benchmark stays honest.

Output: data/detection/{images,labels}/{train,val,test}/ + data/detection/holds.yaml
Usage:  .venv/bin/python scripts/prepare_detection_data.py
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "climbinst"
BENCH = ROOT / "data" / "raw" / "gym_holds" / "bh"
OUT = ROOT / "data" / "detection"
MAX_SIDE = 1600
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def fingerprint(img: np.ndarray) -> np.ndarray:
    """Tiny normalized grayscale thumbnail; robust to resizing/re-encoding."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def main() -> None:
    bench = {p.name: fingerprint(cv2.imread(str(p))) for p in sorted(BENCH.glob("*.jpg"))}
    if OUT.exists():
        shutil.rmtree(OUT)
    stats = {}
    for src_split, dst_split in SPLITS.items():
        (OUT / "images" / dst_split).mkdir(parents=True)
        (OUT / "labels" / dst_split).mkdir(parents=True)
        kept = leaked = empty = n_poly = 0
        for ann_path in sorted((SRC / src_split / "annotations").glob("*.json")):
            ann = json.loads(ann_path.read_text())
            img_path = SRC / src_split / "images" / Path(ann.get("imagePath") or ann_path.stem).name
            if not img_path.exists():
                matches = list((SRC / src_split / "images").glob(ann_path.stem + ".*"))
                if not matches:
                    empty += 1
                    continue
                img_path = matches[0]
            img = cv2.imread(str(img_path))
            if img is None:
                empty += 1
                continue
            fp = fingerprint(img)
            if any(float(fp @ b) / len(fp) > 0.97 for b in bench.values()):
                leaked += 1
                continue
            h, w = img.shape[:2]
            lines = []
            for s in ann.get("shapes", []):
                pts = np.array(s["points"], dtype=np.float32)
                if s.get("shape_type") == "rectangle" and len(pts) == 2:
                    (x0, y0), (x1, y1) = pts
                    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                if len(pts) < 3:
                    continue
                pts = np.clip(pts / [w, h], 0, 1)
                lines.append("0 " + " ".join(f"{v:.5f}" for v in pts.ravel()))
            if not lines:
                empty += 1
                continue
            scale = MAX_SIDE / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            stem = f"{dst_split}_{kept:05d}"
            cv2.imwrite(str(OUT / "images" / dst_split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / "labels" / dst_split / f"{stem}.txt").write_text("\n".join(lines))
            kept += 1
            n_poly += len(lines)
        stats[dst_split] = dict(images=kept, holds=n_poly, dropped_benchmark_leaks=leaked, skipped=empty)
        print(dst_split, stats[dst_split], flush=True)

    # Small fixed validation sample (every 5th val photo) so per-epoch checks are cheap.
    (OUT / "images" / "val_small").mkdir()
    (OUT / "labels" / "val_small").mkdir()
    for p in sorted((OUT / "images" / "val").glob("*.jpg"))[::5]:
        (OUT / "images" / "val_small" / p.name).symlink_to(Path("../../images/val") / p.name)
        (OUT / "labels" / "val_small" / f"{p.stem}.txt").symlink_to(Path("../../labels/val") / f"{p.stem}.txt")

    (OUT / "holds.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\n"
        "val: images/val_small  # 60-photo sample for per-epoch checks; full set: images/val\n"
        "test: images/test\nnames:\n  0: hold\n")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    sys.exit(main())
