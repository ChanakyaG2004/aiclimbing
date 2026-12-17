"""Draw the labeled routes on a photo, one outline color per route_id, plus a crop strip per route.

Usage: .venv/bin/python scripts/show_routes.py 0075.jpg OUT.jpg
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climbing.annotations import image_path, load_holds  # noqa: E402

PALETTE = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
           (255, 128, 0), (128, 0, 255), (255, 255, 255), (0, 0, 0), (128, 255, 128), (255, 128, 128)]


def main() -> None:
    fname, out = sys.argv[1], sys.argv[2]
    holds = load_holds("bh")[fname]
    img = cv2.imread(str(image_path("bh", fname)))
    routes = defaultdict(list)
    for h in holds:
        routes[h.route_id].append(h)
    # Strip of hold crops per route: easiest way to see whether a route is one color.
    rows = []
    for k, (rid, hs) in enumerate(sorted(routes.items(), key=lambda kv: str(kv[0]))):
        crops = []
        for h in hs[:14]:
            x, y, w, hh = cv2.boundingRect(h.polygon)
            c = img[max(y, 0):y + hh, max(x, 0):x + w]
            crops.append(cv2.resize(c, (64, 64)))
        row = np.hstack(crops + [np.zeros((64, 64, 3), np.uint8)] * (14 - len(crops)))
        label = np.zeros((64, 90, 3), np.uint8)
        cv2.putText(label, f"r{rid}", (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        rows.append(np.hstack([label, row]))
    cv2.imwrite(out, np.vstack(rows))
    print(f"{len(routes)} groups (None = unlabeled) -> {out}")


if __name__ == "__main__":
    main()
