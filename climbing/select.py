"""Manual hold selection: click a hold -> its outline; selected holds -> same-color suggestions.

No trained model. Classical color segmentation in Lab space on a downscaled,
white-balanced working copy of the photo. Every coordinate going in or out of
this module is in ORIGINAL image pixels.
"""
import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .color import gray_world, median_color

WORK_SIDE = 1400          # long side of the working copy (speed vs. detail)
KL = 2.0                  # lightness differences count half (shadows, chalk)
AUTO_TOLS = (4, 6, 8, 10, 12, 15, 18, 22, 27)
WALL_AWARE = True
GRABCUT = False
K3 = np.ones((3, 3), np.uint8)
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class WorkImage:
    """Downscaled, white-balanced Lab copy of a photo."""

    def __init__(self, rgb: np.ndarray):
        H, W = rgb.shape[:2]
        self.size = (W, H)
        self.scale = min(1.0, WORK_SIDE / max(H, W))
        if self.scale < 1:
            rgb = cv2.resize(rgb, (round(W * self.scale), round(H * self.scale)),
                             interpolation=cv2.INTER_AREA)
        self.lab = rgb2lab(gray_world(rgb)).astype(np.float32)

    def to_work(self, pts) -> np.ndarray:
        return np.asarray(pts, np.float32) * self.scale

    def to_orig(self, pts) -> list[list[int]]:
        return np.round(np.asarray(pts, np.float32) / self.scale).astype(int).tolist()

    def mask(self, polygon) -> np.ndarray:
        m = np.zeros(self.lab.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(self.to_work(polygon)).astype(np.int32)], 1)
        return m


def _distance(lab: np.ndarray, seed: np.ndarray) -> np.ndarray:
    d = deltaE_ciede2000(lab, np.broadcast_to(seed, lab.shape), kL=KL).astype(np.float32)
    return cv2.GaussianBlur(d, (5, 5), 0)  # smooth texture/noise


def _outline(mask: np.ndarray, near: tuple[int, int] | None = None) -> np.ndarray | None:
    """Clean a binary mask and return one outer contour (N, 2): the one containing
    `near`, else the largest."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, K5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = None
    if near is not None:
        for c in contours:
            if cv2.pointPolygonTest(c, (float(near[0]), float(near[1])), False) >= 0:
                best = c
                break
    if best is None:
        best = max(contours, key=cv2.contourArea)
    best = cv2.approxPolyDP(best, 1.0, True).reshape(-1, 2)
    return best if len(best) >= 3 else None


def _grabcut(work: WorkImage, box, region: np.ndarray, click) -> np.ndarray:
    """Refine a color region's boundary with GrabCut inside the window."""
    x0, y0, x1, y1 = box
    rgb = cv2.cvtColor(work.lab[y0:y1, x0:x1], cv2.COLOR_Lab2RGB)  # float Lab -> RGB 0..1
    img = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    gc = np.full(region.shape, cv2.GC_BGD, np.uint8)
    near = cv2.dilate(region.astype(np.uint8), K5, iterations=3).astype(bool)
    gc[near] = cv2.GC_PR_BGD
    gc[region] = cv2.GC_PR_FGD
    core = cv2.erode(region.astype(np.uint8), K5, iterations=2).astype(bool)
    gc[core] = cv2.GC_FGD
    cv2.circle(gc, click, 3, cv2.GC_FGD, -1)
    try:
        cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return region
    out = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return out if out[click[1], click[0]] else region


def segment_at(work: WorkImage, x: float, y: float, tol: float | None = None) -> dict:
    """Outline the hold under a click. With tol=None the tolerance is chosen
    automatically: grow until the region leaks into the wall, keep the step before."""
    lab = work.lab
    h, w = lab.shape[:2]
    cx, cy = (int(v) for v in work.to_work([x, y]))
    cx, cy = min(max(cx, 0), w - 1), min(max(cy, 0), h - 1)
    R = int(0.09 * max(h, w))
    x0, y0, x1, y1 = max(cx - R, 0), max(cy - R, 0), min(cx + R + 1, w), min(cy + R + 1, h)
    win = lab[y0:y1, x0:x1]
    lx, ly = cx - x0, cy - y0
    patch = win[max(ly - 4, 0):ly + 5, max(lx - 4, 0):lx + 5].reshape(-1, 3)
    d = _distance(win, median_color(patch))
    if WALL_AWARE:
        # Wall color = median of the window's outer ring. A pixel can only join the
        # hold if it is closer to the hold's color than to the wall's.
        ring = np.concatenate([win[:3].reshape(-1, 3), win[-3:].reshape(-1, 3),
                               win[:, :3].reshape(-1, 3), win[:, -3:].reshape(-1, 3)])
        d_wall = _distance(win, np.median(ring, axis=0))
        d = np.where(d < d_wall, d, np.inf).astype(np.float32)
    win_area = d.size
    # Window sides that are inside the image: touching one means the region leaked.
    open_sides = (x0 > 0, y0 > 0, x1 < w, y1 < h)

    def region(t):
        m = cv2.morphologyEx((d <= t).astype(np.uint8), cv2.MORPH_OPEN, K3)
        _, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        lab_id = lbl[ly, lx]
        if lab_id == 0:  # click pixel removed by opening: nearest component within 6 px
            ys, xs = np.nonzero(lbl[max(ly - 6, 0):ly + 7, max(lx - 6, 0):lx + 7])
            if not len(ys):
                return None
            k = np.argmin((ys - min(ly, 6)) ** 2 + (xs - min(lx, 6)) ** 2)
            lab_id = lbl[max(ly - 6, 0) + ys[k], max(lx - 6, 0) + xs[k]]
        bx, by, bw, bh, area = stats[lab_id]
        touches = ((open_sides[0] and bx == 0) or (open_sides[1] and by == 0) or
                   (open_sides[2] and bx + bw >= d.shape[1]) or (open_sides[3] and by + bh >= d.shape[0]))
        return lbl == lab_id, int(area), touches

    chosen, used = None, tol
    if tol is not None:
        r = region(tol)
        chosen = r[0] if r else None
    else:
        prev = None
        for t in AUTO_TOLS:
            r = region(t)
            if r is None:
                continue
            comp, area, touches = r
            if touches or area > 0.35 * win_area:
                break
            if prev and prev > 150 and area > 3 * prev:  # sudden jump = spilled onto the wall
                break
            chosen, used, prev = comp, t, area

    if chosen is not None and GRABCUT:
        chosen = _grabcut(work, (x0, y0, x1, y1), chosen, (lx, ly))
    poly = _outline(chosen, (lx, ly)) if chosen is not None else None
    if poly is None:  # nothing usable: a small circle so the click still counts
        used = None
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        poly = np.stack([lx + 12 * np.cos(ang), ly + 12 * np.sin(ang)], axis=1)
    return {"polygon": work.to_orig(poly + [x0, y0]), "tol": used}


def suggest_same_color(work: WorkImage, polygons: list, tol: float = 12.0,
                       link: float | None = 0.2, limit: int = 80) -> list[list[list[int]]]:
    """Regions elsewhere on the wall matching the color of the selected holds.

    link: max hop between holds as a fraction of image width; suggestions must chain
    back to a selected hold through hops no longer than this (keeps a different
    same-colored route on the far side of the wall out). None = whole wall.
    """
    if not polygons:
        return []
    lab = work.lab
    sel_masks = [work.mask(p) for p in polygons]
    seeds = []
    for m in sel_masks:
        px = lab[m.astype(bool)]
        if len(px):
            c = median_color(px)
            if all(np.linalg.norm(c - s) > 4 for s in seeds):
                seeds.append(c)
    if not seeds:
        return []
    d = np.min([_distance(lab, s) for s in seeds[:6]], axis=0)
    m = cv2.morphologyEx((d <= tol).astype(np.uint8), cv2.MORPH_OPEN, K3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K5)
    selected = np.any(sel_masks, axis=0)
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=4)

    sel_areas = [int(s.sum()) for s in sel_masks]
    med = float(np.median(sel_areas)) if sel_areas else 200.0
    lo, hi = max(25.0, 0.1 * med), 8.0 * med
    cand = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not lo <= area <= hi:
            continue
        comp = lbl == i
        if (comp & selected).sum() > 0.3 * area:  # that's a hold already picked
            continue
        cand.append((i, cents[i]))

    sel_centers = [np.argwhere(s)[:, ::-1].mean(axis=0) for s in sel_masks if s.any()]
    if link is not None:  # grow outward from the selected holds, hop by hop
        max_hop = link * lab.shape[1]
        accepted, frontier, pool = [], list(sel_centers), list(cand)
        while frontier and pool:
            c = frontier.pop()
            near = [p for p in pool if np.hypot(*(p[1] - c)) <= max_hop]
            for p in near:
                pool.remove(p)
                accepted.append(p)
                frontier.append(p[1])
        cand = accepted

    origin = np.mean(sel_centers, axis=0)
    cand.sort(key=lambda p: np.hypot(*(p[1] - origin)))
    out = []
    for i, _ in cand[:limit]:
        poly = _outline(lbl == i)
        if poly is not None:
            out.append(work.to_orig(poly))
    return out
