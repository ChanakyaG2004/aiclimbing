"""Tune and score color-based route selection on the 40 sample routes.

Step 1 (slow, once): find all shapes in each sample photo and cache them.
Step 2 (fast): for each threshold pair, select routes and score against the truth.
Scores are leave-one-route-out: thresholds are picked on the other 39 routes.

Usage: .venv/bin/python scripts/tune_autoselect.py [--rebuild]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from climbing.autoselect import color_point_filter, select_route, shape_colors  # noqa: E402
from climbing.color import load_rgb  # noqa: E402
from eval_autoselect import masks_of, match  # noqa: E402

SAMPLES = ROOT / "data" / "route_samples"
CACHE = SAMPLES / "found_shapes"
FIND_ARGS = dict(grid=80, large_covers=True)  # + color-guided points (see build_cache)


def build_cache(routes) -> None:
    from climbing.segment import Segmenter
    seg = Segmenter()
    CACHE.mkdir(exist_ok=True)
    for r in routes:
        out = CACHE / (r["file"] + ".json")
        if out.exists():
            continue
        rgb = load_rgb(SAMPLES / r["file"])
        seg.set_image(r["file"], rgb)
        f = color_point_filter(rgb, r["color"])
        out.write_text(json.dumps(seg.find_all(r["file"], point_filter=f, **FIND_ARGS)))
        print("cached", out.name, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    routes = json.loads((SAMPLES / "sources.json").read_text())["routes"]
    if args.rebuild and CACHE.exists():
        for f in CACHE.glob("*.json"):
            f.unlink()
    build_cache(routes)

    data = []
    for r in routes:
        shapes = json.loads((CACHE / (r["file"] + ".json")).read_text())
        rgb = load_rgb(SAMPLES / r["file"])
        m = match(masks_of(r["true_holds"], rgb.shape), masks_of([s["polygon"] for s in shapes], rgb.shape))
        data.append(dict(r=r, rgb=rgb, shapes=shapes, colors=shape_colors(rgb, shapes),
                         on_route=set(m.values()), n_true=len(r["true_holds"])))
    find = np.mean([len(d["on_route"]) / d["n_true"] for d in data])
    print(f"hold finding: {find:.0%} of true route holds outlined")

    grid = list(itertools.product([14, 18, 22, 26], [6, 8, 10, 12], [0.3, 0.4, 0.5, None], [0.15, 0.25, None]))
    scores = {}  # (seed, route) -> list of (p, r, f1) per route
    for sd, rd, band, link in grid:
        res = []
        for d in data:
            chosen = set(select_route(d["rgb"], d["shapes"], d["r"]["color"], sd, rd, band, link, colors=d["colors"]))
            tp = len(chosen & d["on_route"])
            p = tp / len(chosen) if chosen else 0.0
            rc = tp / d["n_true"]
            res.append((p, rc, 2 * p * rc / (p + rc) if tp else 0.0))
        scores[(sd, rd, band, link)] = res

    held = []
    for i in range(len(data)):
        best = max(grid, key=lambda g: np.mean([s[2] for j, s in enumerate(scores[g]) if j != i]))
        held.append(scores[best][i])
    held = np.array(held)
    best_all = max(grid, key=lambda g: np.mean([s[2] for s in scores[g]]))
    print(f"best settings overall: seed {best_all[0]}, route {best_all[1]}, center band {best_all[2]}, link {best_all[3]}")
    print(f"route selection (leave-one-out): precision {held[:, 0].mean():.2f}  recall {held[:, 1].mean():.2f}  "
          f"F1 {held[:, 2].mean():.2f};  routes with F1 >= 0.8: {np.mean(held[:, 2] >= .8):.0%}")
    # Practical view: fix-up clicks needed = wrong holds to remove + route holds to add
    fixes = []
    for d in data:
        chosen = set(select_route(d["rgb"], d["shapes"], d["r"]["color"], *best_all, colors=d["colors"]))
        fixes.append(len(chosen - d["on_route"]) + (d["n_true"] - len(chosen & d["on_route"])))
    print(f"fix-up clicks per route: median {np.median(fixes):.0f} (median route has "
          f"{np.median([d['n_true'] for d in data]):.0f} holds)")
    per = sorted(zip([s[2] for s in scores[best_all]], [d["r"]["file"] + " " + d["r"]["color"] for d in data]))
    print("worst routes:", ", ".join(f"{n} {f:.2f}" for f, n in per[:6]))


if __name__ == "__main__":
    main()
