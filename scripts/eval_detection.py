"""Benchmark automatic hold detection, alone and end-to-end with color route finding.

On the Kaggle benchmark photos (held out of training by prepare_detection_data.py):
 1. Detection: a hand-labeled hold counts as found if a detected hold overlaps it
    with mask IoU >= 0.5.
 2. End-to-end: for every labeled route, tap the center of each of its holds,
    pick the detected hold under the tap, run color+location route finding on the
    DETECTED holds, then score against the true route.

Usage: .venv/bin/python scripts/eval_detection.py [--weights models/holds-seg.pt] [--save-viz]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.annotations import image_path, load_holds  # noqa: E402
from climbing.color import find_route, hold_pixels, load_rgb, pairwise_distance  # noqa: E402
from climbing.detect import detect_holds, hold_at  # noqa: E402

METHOD, THRESHOLD, LINK = "ciede-lowL", 9.4, 0.20  # best settings from eval_color.py
S = 4  # rasterize masks at 1/4 resolution for IoU (plenty accurate, much faster)


def masks(holds, shape):
    h, w = shape[0] // S, shape[1] // S
    out = []
    for hd in holds:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [(hd.polygon // S).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out


def match(gt, det, shape, iou_min=0.5):
    """Greedy one-to-one matching by mask IoU. Returns {gt_idx: det_idx}."""
    gm, dm = masks(gt, shape), masks(det, shape)
    pairs = []
    for i, g in enumerate(gm):
        ys, xs = np.nonzero(g)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        for j, d in enumerate(dm):
            inter = np.logical_and(g[y0:y1, x0:x1], d[y0:y1, x0:x1]).sum()
            if inter:
                iou = inter / (g.sum() + d.sum() - inter)
                if iou >= iou_min:
                    pairs.append((iou, i, j))
    used_g, used_d, out = set(), set(), {}
    for iou, i, j in sorted(pairs, reverse=True):
        if i not in used_g and j not in used_d:
            out[i] = j
            used_g.add(i)
            used_d.add(j)
    return out


def score(pred: set, truth: set):
    tp = len(pred & truth)
    if not pred or not tp:
        return 0.0, 0.0, 0.0
    p, r = tp / len(pred), tp / len(truth)
    return p, r, 2 * p * r / (p + r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "holds-seg.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--save-viz", action="store_true")
    args = ap.parse_args()

    det_tp = det_fp = det_fn = 0
    by_size = defaultdict(lambda: [0, 0])  # size bucket -> [found, total]
    e2e = []
    for f, gt in load_holds("bh").items():
        rgb = load_rgb(image_path("bh", f))
        det = detect_holds(rgb, Path(args.weights), conf=args.conf)
        m = match(gt, det, rgb.shape)
        det_tp += len(m)
        det_fn += len(gt) - len(m)
        det_fp += len(det) - len(m)
        for i, g in enumerate(gt):
            area = cv2.contourArea(g.polygon.astype(np.float32))
            bucket = "small (<40px)" if area < 40 ** 2 else "medium" if area < 120 ** 2 else "large (>120px)"
            by_size[bucket][0] += i in m
            by_size[bucket][1] += 1

        if args.save_viz:
            viz = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for d in det:
                cv2.polylines(viz, [d.polygon], True, (0, 255, 0), 3)
            for i, g in enumerate(gt):
                if i not in m:
                    cv2.polylines(viz, [g.polygon], True, (0, 0, 255), 3)
            (ROOT / "data" / "demos").mkdir(exist_ok=True)
            cv2.imwrite(str(ROOT / "data" / "demos" / f"detect_{f}"), cv2.resize(viz, None, fx=0.45, fy=0.45))

        routes = defaultdict(set)
        for g in gt:
            if g.route_id:
                routes[g.route_id].add(g.idx)
        if not routes or not det:
            continue
        det_to_gt = {j: i for i, j in m.items()}
        dist = pairwise_distance(hold_pixels(rgb, det), METHOD)
        centers = np.array([d.center for d in det])
        for members in routes.values():
            if len(members) < 3:
                continue
            for seed in members:
                cx, cy = gt[seed].center
                tapped = hold_at(det, cx, cy)
                if tapped is None:
                    e2e.append((0.0, 0.0, 0.0))
                    continue
                pred_det = find_route(dist, tapped, THRESHOLD, centers, LINK * rgb.shape[1])
                # Map to GT ids; unmatched detections get unique ids so they count as wrong.
                pred = {det_to_gt.get(j, ("unmatched", j)) for j in pred_det}
                e2e.append(score(pred, members))

    print(f"Detection on {len(load_holds('bh'))} benchmark photos (IoU >= 0.5):")
    print(f"  recall {det_tp / (det_tp + det_fn):.2f}  ({det_tp}/{det_tp + det_fn} labeled holds found)")
    print(f"  precision {det_tp / max(det_tp + det_fp, 1):.2f}  "
          f"({det_fp} detections not matching a labeled hold; some are real but unlabeled)")
    for b in ("small (<40px)", "medium", "large (>120px)"):
        found, tot = by_size[b]
        print(f"  {b:15s} recall {found / max(tot, 1):.2f}  ({tot} holds)")
    arr = np.array(e2e)
    print(f"\nEnd-to-end (detect -> tap -> color route), {len(arr)} taps:")
    print(f"  precision {arr[:, 0].mean():.2f}  recall {arr[:, 1].mean():.2f}  F1 {arr[:, 2].mean():.2f}")
    print("  (hand-drawn outlines scored F1 0.60 with the same settings)")


if __name__ == "__main__":
    main()
