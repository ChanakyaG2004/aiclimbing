"""Make sample photos that each frame ONE complete route.

The Kaggle gym photos (data/raw/gym_holds/bh) label which holds belong to which route.
For every route with enough holds, crop the photo to the route's holds plus a margin
(portrait-shaped, like a photo someone would take of a climb), and label it with its
hold color (named by hand, see COLOR_NAMES) so the user knows which holds to click.

Output: data/route_samples/NN.jpg + sources.json (includes the route's true hold
outlines in crop coordinates, for testing later).
Usage:  .venv/bin/python scripts/build_route_samples.py [--min-holds 5]
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.annotations import image_path, load_holds  # noqa: E402

OUT = ROOT / "data" / "route_samples"
SAME_VIEW_IOU = 0.8  # two crops overlapping this much look like the same photo; keep one

# Route colors named by hand from the hold crops (automatic naming was wrong ~1 in 3 times
# under gym lighting). Key: "<photo>:<route_id>". Routes not listed here are skipped.
COLOR_NAMES = {
    "0074.jpg:13": "dark green", "0074.jpg:5": "green", "0074.jpg:6": "yellow", "0074.jpg:7": "light blue",
    "0074.jpg:9": "purple", "0074.jpg:3": "maroon", "0074.jpg:4": "white", "0074.jpg:10": "cream",
    "0074.jpg:8": "orange", "0074.jpg:12": "red", "0074.jpg:14": "navy", "0074.jpg:11": "light green",
    "0074.jpg:1": "black", "0074.jpg:16": "white", "0074.jpg:0": "black",
    "0075.jpg:1": "green", "0075.jpg:3": "salmon", "0075.jpg:2": "orange", "0075.jpg:4": "yellow",
    "0075.jpg:7": "purple", "0075.jpg:5": "grey",
    "0457.jpg:1": "teal", "0457.jpg:4": "yellow & grey", "0457.jpg:3": "teal", "0457.jpg:5": "pink",
    "0457.jpg:6": "yellow", "0457.jpg:2": "salmon",
    "0502.jpg:4": "beige", "0502.jpg:5": "red", "0502.jpg:0": "yellow", "0502.jpg:10": "grey",
    "0502.jpg:6": "orange", "0502.jpg:7": "green",
    "0518.jpg:3": "maroon", "0518.jpg:2": "black", "0518.jpg:5": "white", "0518.jpg:6": "orange",
    "0518.jpg:4": "grey",
    "0530.jpg:3": "lime", "0530.jpg:2": "orange", "0530.jpg:0": "maroon", "0530.jpg:1": "beige",
    "0530.jpg:4": "grey",
    "0917.jpg:7": "grey-blue", "0917.jpg:4": "white", "0917.jpg:3": "yellow", "0917.jpg:5": "mint",
    "0917.jpg:9": "red", "0917.jpg:2": "maroon", "0917.jpg:6": "brown",
}
MARGIN = 0.15        # extra space around the route, as a fraction of its size
MIN_ASPECT = 0.75    # crops are at least this wide relative to height (3:4 portrait)


def box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-holds", type=int, default=5)
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    records = []
    for fname, holds in sorted(load_holds("bh").items()):
        routes = defaultdict(list)
        for h in holds:
            if h.route_id:
                routes[h.route_id].append(h)
        routes = {r: hs for r, hs in routes.items() if len(hs) >= args.min_holds}
        if not routes:
            continue
        img = cv2.imread(str(image_path("bh", fname)))
        H, W = img.shape[:2]
        kept_boxes = []
        for rid, rh in sorted(routes.items(), key=lambda kv: -len(kv[1])):
            color = COLOR_NAMES.get(f"{fname}:{rid}")
            if color is None:
                continue
            # Crop box: the route's holds + margin, widened to at least 3:4 portrait.
            x, y, w, h = cv2.boundingRect(np.vstack([hd.polygon for hd in rh]))
            cx, cy = x + w / 2, y + h / 2
            w, h = w * (1 + 2 * MARGIN), h * (1 + 2 * MARGIN)
            w = max(w, h * MIN_ASPECT)
            x0, x1 = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
            y0, y1 = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H))
            if any(box_iou((x0, y0, x1, y1), b) > SAME_VIEW_IOU for b in kept_boxes):
                continue  # nearly the same view as a route we already kept (which has more holds)
            kept_boxes.append((x0, y0, x1, y1))
            crop = img[y0:y1, x0:x1]

            name = f"{len(records) + 1:02d}.jpg"
            cv2.imwrite(str(OUT / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            records.append({
                "file": name, "label": f"{color.capitalize()} route", "color": color,
                "holds": len(rh), "source": f"data/raw/gym_holds/bh/{fname}", "route_id": rid,
                "crop": [x0, y0, x1, y1],
                "true_holds": [(hd.polygon - [x0, y0]).tolist() for hd in rh],
            })

    (OUT / "sources.json").write_text(json.dumps(
        {"license": "CC BY-NC-SA 4.0 (Kaggle 'Indoor Climbing Gym Hold and Route Segmentation'), "
                    "non-commercial use only", "routes": records}))
    print(f"wrote {len(records)} route photos to {OUT.relative_to(ROOT)}")
    sizes = np.array([[r["crop"][2] - r["crop"][0], r["crop"][3] - r["crop"][1]] for r in records])
    print("median size %dx%d px; colors:" % tuple(np.median(sizes, axis=0)),
          dict(sorted({c: sum(r["color"] == c for r in records) for c in {r["color"] for r in records}}.items())))


if __name__ == "__main__":
    main()
