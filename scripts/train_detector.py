"""Train the hold segmentation model (YOLO11-seg, fine-tuned from COCO weights).

Usage: .venv/bin/python scripts/train_detector.py [--model yolo11n-seg.pt] [--epochs 40] [--imgsz 1024]
Best weights end up in models/holds-seg.pt
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-seg.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=896)  # holds are small; don't shrink photos too much
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of train set (quick tests)")
    ap.add_argument("--name", default="holds")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-val", action="store_true", help="skip validation (timing tests)")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data" / "detection" / "holds.yaml"),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        fraction=args.fraction, project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        max_det=600,          # busy gym walls can have hundreds of holds
        fliplr=0.5, flipud=0.0, degrees=5,  # walls have a real "up"; keep small rotations only
        hsv_h=0.0,            # never shift hue: hold COLOR is what we use downstream
        patience=15, workers=args.workers, plots=True, val=not args.no_val,
    )
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "holds-seg.pt")
    print("saved", ROOT / "models" / "holds-seg.pt")


if __name__ == "__main__":
    main()
