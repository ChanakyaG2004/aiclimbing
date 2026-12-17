"""Benchmark automatic route selection on the 40 sample routes (data/route_samples).

Each sample knows its route color ("yellow") and its true holds. We measure:
 1. Hold finding: what share of the route's true holds were outlined at all
    (IoU >= 0.5 with some found shape).
 2. Route selection: of the holds auto-selected for the named color, how many are
    really on the route (precision), and how many route holds were selected (recall).

Usage: .venv/bin/python scripts/eval_autoselect.py [--grid 40] [--only-find]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.color import load_rgb  # noqa: E402
from climbing.segment import Segmenter  # noqa: E402

SAMPLES = ROOT / "data" / "route_samples"


def masks_of(polys, shape, s=2):
    out = []
    for p in polys:
        m = np.zeros((shape[0] // s, shape[1] // s), np.uint8)
        cv2.fillPoly(m, [(np.asarray(p) // s).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out


def match(true_m, found_m, iou_min=0.5):
    """{true_idx: found_idx} greedy one-to-one by IoU."""
    pairs = []
    for i, t in enumerate(true_m):
        ta = t.sum()
        for j, f in enumerate(found_m):
            inter = (t & f).sum()
            if inter:
                iou = inter / (ta + f.sum() - inter)
                if iou >= iou_min:
                    pairs.append((iou, i, j))
    used_t, used_f, out = set(), set(), {}
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_t and j not in used_f:
            out[i] = j
            used_t.add(i)
            used_f.add(j)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--only-find", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not args.only_find:
        from climbing.autoselect import select_route  # noqa: E402

    routes = json.loads((SAMPLES / "sources.json").read_text())["routes"]
    if args.limit:
        routes = routes[: args.limit]
    seg = Segmenter()
    find_recall, times, n_found = [], [], []
    prec, rec, f1s = [], [], []
    for r in routes:
        rgb = load_rgb(SAMPLES / r["file"])
        t = time.time()
        seg.set_image(r["file"], rgb)
        found = seg.find_all(r["file"], grid=args.grid)
        times.append(time.time() - t)
        n_found.append(len(found))
        true_m = masks_of(r["true_holds"], rgb.shape)
        found_m = masks_of([f["polygon"] for f in found], rgb.shape)
        m = match(true_m, found_m)
        find_recall.append(len(m) / len(true_m))
        if args.only_find:
            continue
        chosen = set(select_route(rgb, found, r["color"]))
        route_found = set(m.values())
        tp = len(chosen & route_found)
        p = tp / len(chosen) if chosen else 0.0
        rc = tp / len(true_m)
        prec.append(p)
        rec.append(rc)
        f1s.append(2 * p * rc / (p + rc) if tp else 0.0)
        print(f"  {r['file']} {r['color']:14s} found {len(m):2d}/{len(true_m):2d} true holds | "
              f"selected {len(chosen):2d}: {tp:2d} right -> P {p:.2f} R {rc:.2f}", flush=True)

    print(f"\n{len(routes)} routes")
    print(f"  hold finding: {np.mean(find_recall):.0%} of true route holds outlined "
          f"(median {np.median(n_found):.0f} shapes/photo, {np.mean(times):.1f}s/photo)")
    if f1s:
        print(f"  route selection: precision {np.mean(prec):.2f}  recall {np.mean(rec):.2f}  F1 {np.mean(f1s):.2f}  "
              f"(routes with F1 >= 0.8: {np.mean(np.array(f1s) >= 0.8):.0%})")


if __name__ == "__main__":
    main()
