"""How well does click-to-outline match hand-drawn hold outlines?

Clicks the center of every labeled hold on the Kaggle benchmark photos and compares
SAM's outline with the hand-drawn polygon (IoU: 1.0 = identical, >0.7 = good outline).

Usage: .venv/bin/python scripts/eval_segment.py [--model facebook/sam2.1-hiera-small] [--images 4]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.annotations import image_path, load_holds  # noqa: E402
from climbing.color import load_rgb  # noqa: E402
from climbing.segment import MODEL_ID, Segmenter  # noqa: E402


def poly_mask(poly, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    return m.astype(bool)


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return inter / max(np.logical_or(a, b).sum(), 1)


def click_point(poly):
    """A point surely inside the hold: the interior pixel farthest from the edge."""
    x, y, w, h = cv2.boundingRect(poly)
    m = np.zeros((h + 2, w + 2), np.uint8)
    cv2.fillPoly(m, [poly - [x - 1, y - 1]], 1)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    yy, xx = np.unravel_index(np.argmax(d), d.shape)
    return x - 1 + xx, y - 1 + yy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--images", type=int, default=4)
    ap.add_argument("--save-viz", action="store_true")
    args = ap.parse_args()

    t = time.time()
    seg = Segmenter(args.model)
    print(f"loaded {args.model} on {seg.device} in {time.time() - t:.1f}s")
    photos = [f for f, hs in load_holds("bh").items() if any(h.route_id for h in hs)][: args.images]
    best_ious, oracle_ious, enc_t, click_t = [], [], [], []
    for f in photos:
        holds = [h for h in load_holds("bh")[f] if h.kind == "hold"]
        rgb = load_rgb(image_path("bh", f))
        t = time.time()
        seg.set_image(f, rgb)
        enc_t.append(time.time() - t)
        viz = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if args.save_viz else None
        for h in holds:
            gt = poly_mask(h.polygon, rgb.shape)
            x, y = click_point(h.polygon)
            t = time.time()
            cands = seg.outline(f, x, y)
            click_t.append(time.time() - t)
            ious = [iou(gt, poly_mask(c["polygon"], rgb.shape)) for c in cands] or [0.0]
            best_ious.append(ious[0])          # what the user sees first
            oracle_ious.append(max(ious))      # best of the 3 (reachable with smaller/larger)
            if viz is not None and cands:
                cv2.polylines(viz, [np.array(cands[0]["polygon"], np.int32)], True, (0, 255, 0), 3)
                cv2.circle(viz, (int(x), int(y)), 6, (255, 255, 255), -1)
        if viz is not None:
            (ROOT / "data" / "demos").mkdir(exist_ok=True)
            cv2.imwrite(str(ROOT / "data" / "demos" / f"segment_{f}"), cv2.resize(viz, None, fx=0.5, fy=0.5))

    b, o = np.array(best_ious), np.array(oracle_ious)
    print(f"{len(b)} clicks on {len(photos)} photos")
    print(f"  first guess:  median IoU {np.median(b):.2f}   good (>0.7) {np.mean(b > 0.7):.0%}   bad (<0.3) {np.mean(b < 0.3):.0%}")
    print(f"  best of 3:    median IoU {np.median(o):.2f}   good (>0.7) {np.mean(o > 0.7):.0%}   bad (<0.3) {np.mean(o < 0.3):.0%}")
    print(f"  speed: encode photo {np.mean(enc_t):.2f}s (once per photo), per click {np.median(click_t) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
