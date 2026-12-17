"""Measure how well 'tap one hold -> find its route by color' works.

For every labeled route (>= 3 holds) and every hold on it used as the tapped seed,
compare the predicted hold set with the true route:
  precision = fraction of returned holds that really are on the route
  recall    = fraction of the route's holds that were returned
Thresholds are chosen leave-one-image-out so the score is honest.

Usage: .venv/bin/python scripts/eval_color.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climbing.annotations import image_path, load_holds  # noqa: E402
from climbing.color import METHODS, find_route, hold_pixels, load_rgb, pairwise_distance  # noqa: E402


WIDTH = 2800  # all bh photos are 2800x1864
LINKS = [0.06, 0.08, 0.10, 0.12, 0.15, 0.2, 0.25, 0.3]


def score(pred: set, truth: set) -> tuple[float, float, float]:
    tp = len(pred & truth)
    p, r = tp / len(pred), tp / len(truth)
    return p, r, (2 * p * r / (p + r) if tp else 0.0)


def evaluate(dists: dict, images: dict, params: list, centers: dict) -> dict:
    """results[image][(threshold, link)] -> list of (p, r, f1), one per (route, tapped hold).
    link is the max hop between holds as a fraction of image width (None = color only)."""
    results = defaultdict(lambda: defaultdict(list))
    for f, holds in images.items():
        routes = defaultdict(set)
        for h in holds:
            if h.route_id:
                routes[h.route_id].add(h.idx)
        for members in routes.values():
            if len(members) < 3:
                continue
            for seed in members:
                for t, link in params:
                    pred = find_route(dists[f], seed, t, centers[f],
                                      None if link is None else link * WIDTH)
                    results[f][(t, link)].append(score(set(pred), members))
    return results


def report(name: str, results: dict, thresholds: list) -> float:
    mean_f1 = lambda imgs, t: np.mean([s[2] for g in imgs for s in results[g][t]] or [0])
    imgs = list(results)
    held_out, per_img = [], {}
    for f in imgs:  # leave-one-image-out threshold selection
        best_t = max(thresholds, key=lambda t: mean_f1([g for g in imgs if g != f], t))
        held_out += results[f][best_t]
        per_img[f] = np.mean([s[2] for s in results[f][best_t]])
    arr = np.array(held_out)
    best = max(thresholds, key=lambda t: mean_f1(imgs, t))
    link = "color only" if best[1] is None else f"link={best[1]:.0%} of width"
    print(f"== {name:30s} threshold={best[0]:5.1f} {link:20s} precision {arr[:, 0].mean():.2f}   "
          f"recall {arr[:, 1].mean():.2f}   F1 {arr[:, 2].mean():.2f}   "
          f"perfect {np.mean(arr[:, 2] >= 0.999):.0%}   ({len(arr)} taps)")
    print("   per image F1: " + "  ".join(f"{f[:4]}={v:.2f}" for f, v in per_img.items()))
    return arr[:, 2].mean()


def main() -> None:
    images = {f: hs for f, hs in load_holds("bh").items() if any(h.route_id for h in hs)}
    print(f"{len(images)} images with route labels\n")
    centers = {f: np.array([h.center for h in hs]) for f, hs in images.items()}
    pixels = {f: hold_pixels(load_rgb(image_path("bh", f)), hs, white_balance=True)
              for f, hs in images.items()}
    for method in METHODS:
        dists = {f: pairwise_distance(pixels[f], method) for f in images}
        hi = np.percentile(np.concatenate([d.ravel() for d in dists.values()]), 40)
        thresholds = np.linspace(0, hi, 26)[1:]
        for links in ([None], LINKS):
            params = [(t, l) for t in thresholds for l in links]
            tag = "color only" if links == [None] else "color + location"
            report(f"{method} | {tag}", evaluate(dists, images, params, centers), params)


if __name__ == "__main__":
    main()
