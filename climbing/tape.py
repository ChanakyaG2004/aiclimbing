"""Find the tape gyms stick next to start and finish holds.

For each hold, look in a ring just around it for a small, compact patch whose color
matches neither the hold nor the wall around it (gyms use colored or white tape).
The patch must lie ENTIRELY inside the ring: a patch that reaches the ring's outer edge
is part of something bigger (a neighboring hold, a volume's edge, a window), not tape.
No model: plain color tests on the photo.
"""
import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

RING = 0.45          # how far around the hold to look, as a fraction of the hold's size
MIN_GAP = 2          # px: skip the hold's own edge
NOT_HOLD = 10.0      # tape color differs from the hold by at least this (CIEDE2000)
NOT_WALL = 22.0      # ...and from the wall around the hold
TAPE_AREA = (0.015, 0.45)  # tape patch area, as a fraction of the hold's area
MIN_FILL = 0.5       # tape strips are compact: patch area / its rotated bounding box


def tape_scores(rgb: np.ndarray, polygons: list) -> list[float]:
    """For each hold: area of tape-like patches next to it / hold area (0 = no tape)."""
    H, W = rgb.shape[:2]
    out = []
    for poly in polygons:
        p = np.asarray(poly, np.int32)
        x, y, w, h = cv2.boundingRect(p)
        if x <= 3 or y <= 3 or x + w >= W - 4 or y + h >= H - 4:
            out.append(0.0)   # cut off by the photo's edge: can't see around it, don't guess
            continue
        size = max(w, h)
        pad = int(RING * size) + MIN_GAP + 2
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        crop = rgb[y0:y1, x0:x1]
        hold = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(hold, [p - [x0, y0]], 1)
        area = max(int(hold.sum()), 1)
        k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        reach = cv2.dilate(hold, k(int(RING * size) + MIN_GAP))
        ring = reach & ~cv2.dilate(hold, k(MIN_GAP)) & 1
        # The ring's outer edge (and the photo's edge): anything touching it continues beyond.
        outer = (reach & ~cv2.erode(reach, k(2)) & 1).astype(bool)
        outer[[0, -1], :] = True
        outer[:, [0, -1]] = True
        if ring.sum() < 10:
            out.append(0.0)
            continue
        lab = rgb2lab(crop)
        hold_px = lab[cv2.erode(hold, k(2)).astype(bool)]
        if len(hold_px) < 5:
            hold_px = lab[hold.astype(bool)]
        hold_c = np.median(hold_px, axis=0)
        wall_c = np.median(lab[ring.astype(bool)], axis=0)   # the ring is mostly wall
        d_hold = deltaE_ciede2000(np.broadcast_to(hold_c, lab.shape), lab, kL=2)
        d_wall = deltaE_ciede2000(np.broadcast_to(wall_c, lab.shape), lab, kL=2)
        cand = ((d_hold > NOT_HOLD) & (d_wall > NOT_WALL) & ring.astype(bool)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k(1))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        tape = 0
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if not TAPE_AREA[0] * area <= a <= TAPE_AREA[1] * area:
                continue
            if outer[labels == i].any():
                continue   # extends past the ring: part of a neighbor, not tape
            pts = np.column_stack(np.nonzero(labels == i)[::-1]).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            if a / max(rw * rh, 1) >= MIN_FILL:
                tape += a
        out.append(tape / area)
    return out
