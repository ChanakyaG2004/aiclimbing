"""Simulate a tap on one hold and draw what the color detector returns.

  green  = correctly found (on the route)
  red    = wrongly added (not on the route) -> user would tap to remove
  orange = missed (on the route, not found) -> user would tap to add
  white ring = the tapped hold

Usage: .venv/bin/python scripts/demo_color.py IMAGE ROUTE_ID OUT.jpg
       .venv/bin/python scripts/demo_color.py --corrections   (fix-up taps stats)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climbing.annotations import image_path, load_holds  # noqa: E402
from climbing.color import find_route, hold_pixels, load_rgb, pairwise_distance  # noqa: E402

# Best settings from scripts/eval_color.py
METHOD, THRESHOLD, LINK = "ciede-lowL", 9.4, 0.20


def detect(fname: str, holds, seed: int) -> list[int]:
    rgb = load_rgb(image_path("bh", fname))
    dist = pairwise_distance(hold_pixels(rgb, holds), METHOD)
    centers = np.array([h.center for h in holds])
    return find_route(dist, seed, THRESHOLD, centers, LINK * rgb.shape[1])


def corrections() -> None:
    fixes, sizes = [], []
    for f, holds in load_holds("bh").items():
        rgb = load_rgb(image_path("bh", f))
        dist = pairwise_distance(hold_pixels(rgb, holds), METHOD)
        centers = np.array([h.center for h in holds])
        routes = {}
        for h in holds:
            if h.route_id:
                routes.setdefault(h.route_id, set()).add(h.idx)
        for members in routes.values():
            if len(members) < 3:
                continue
            for seed in members:
                pred = set(find_route(dist, seed, THRESHOLD, centers, LINK * rgb.shape[1]))
                fixes.append(len(pred ^ members))
                sizes.append(len(members))
    fixes, sizes = np.array(fixes), np.array(sizes)
    print(f"{len(fixes)} taps. Fix-up taps needed after detection:")
    print(f"  median {np.median(fixes):.0f}, mean {fixes.mean():.1f}  "
          f"(vs. median route size {np.median(sizes):.0f} holds if tapping each by hand)")
    for k in (0, 2, 4, 6):
        print(f"  <= {k} fixes: {np.mean(fixes <= k):.0%}")
    print(f"  detection saves taps vs. manual on {np.mean(fixes < sizes - 1):.0%} of routes")


def draw(fname: str, route_id: str, out: str) -> None:
    holds = load_holds("bh")[fname]
    members = {h.idx for h in holds if h.route_id == route_id}
    seed = min(members, key=lambda i: holds[i].center[1] * -1)  # lowest hold = a start hold
    pred = set(detect(fname, holds, seed))
    img = cv2.imread(str(image_path("bh", fname)))
    img = (img * 0.55).astype(np.uint8)  # dim so outlines pop
    for h in holds:
        i = h.idx
        color = (0, 220, 0) if i in pred and i in members else \
                (0, 0, 255) if i in pred else (0, 165, 255) if i in members else None
        if color:
            cv2.polylines(img, [h.polygon], True, color, 7)
    cx, cy = map(int, holds[seed].center)
    cv2.circle(img, (cx, cy), 60, (255, 255, 255), 6)
    tp = len(pred & members)
    msg = f"route {route_id}: found {tp}/{len(members)}  wrong {len(pred - members)}  missed {len(members - pred)}"
    cv2.putText(img, msg, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    cv2.imwrite(out, cv2.resize(img, None, fx=0.45, fy=0.45))
    print(msg, "->", out)


if __name__ == "__main__":
    if sys.argv[1] == "--corrections":
        corrections()
    else:
        draw(*sys.argv[1:4])
