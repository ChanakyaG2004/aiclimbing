"""Pick a route's holds automatically from its color name ("Yellow route").

Input: every hold-like shape found in the photo (Segmenter.find_all) and a color name.
 1. Measure each shape's color (CIELAB, white-balanced, chalk/shadow pixels dropped).
 2. Compare with a rough reference color for the name -> the clearly matching holds.
 3. Re-center on how those holds actually look in THIS photo (lighting shifts colors a
    lot between photos, but much less within one photo) and add every hold close to that.
Thresholds are set in scripts/eval_autoselect.py on the 40 sample routes.
"""
import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .annotations import Hold
from .color import gray_world, hold_pixels, median_color

# Rough CIELAB (L, a, b) for each color name as it tends to look in gym photos.
REFERENCE_LAB = {
    "red": (40, 50, 30), "maroon": (28, 28, 10), "orange": (60, 45, 60), "salmon": (58, 35, 25),
    "brown": (40, 15, 25), "yellow": (75, 5, 70), "lime": (72, -30, 55), "green": (50, -40, 30),
    "dark green": (33, -22, 12), "light green": (70, -35, 30), "mint": (75, -25, 10),
    "teal": (50, -25, -5), "light blue": (65, -5, -25), "blue": (45, 5, -40), "navy": (25, 5, -20),
    "grey-blue": (55, -3, -12), "purple": (35, 30, -25), "pink": (55, 55, 0), "white": (85, 0, 3),
    "cream": (82, 2, 15), "beige": (70, 5, 18), "grey": (55, 0, 0), "black": (20, 0, 0),
}
ALIASES = {"yellow & grey": "yellow", "gray": "grey", "violet": "purple", "magenta": "pink",
           "tan": "beige", "off-white": "cream"}

SEED_DIST = 18.0     # CIEDE2000 (lightness weighted down) to the name's reference: clear match
ROUTE_DIST = 12.0    # distance to the route's in-photo color: also on the route
MAX_SEED_SHARE = 0.5  # if "clear matches" are most of the wall, the reference is too loose
CENTER_BAND = 0.4    # route holds sit within this fraction of the width from the center
LINK = None          # linking holds by distance was tested and hurt (route holds can be far apart)


def normalize_color(name: str) -> str | None:
    n = name.lower().replace(" route", "").replace("-", " ").strip()
    n = ALIASES.get(n, n)
    n = {"grey blue": "grey-blue"}.get(n, n)
    return n if n in REFERENCE_LAB else None


def _dist(colors: np.ndarray, ref: np.ndarray, kL: float = 2.0) -> np.ndarray:
    return deltaE_ciede2000(np.broadcast_to(ref, colors.shape), colors, kL=kL)


def shape_colors(rgb: np.ndarray, shapes: list[dict]) -> np.ndarray:
    holds = [Hold(idx=i, polygon=np.asarray(s["polygon"], np.int32), kind="hold", route_id=None)
             for i, s in enumerate(shapes)]
    return np.array([median_color(p) for p in hold_pixels(rgb, holds)])


def select_route(rgb: np.ndarray, shapes: list[dict], color: str,
                 seed_dist: float = SEED_DIST, route_dist: float = ROUTE_DIST,
                 center_band: float | None = CENTER_BAND, link: float | None = LINK,
                 colors: np.ndarray | None = None) -> list[int]:
    """Indices into `shapes` of the holds that belong to the `color` route.

    center_band: only holds within this horizontal distance of the photo's center (as a
        fraction of its width) qualify; a route photo is framed around its route.
    link: grow the route outward from its best-matching hold, adding a matching hold only
        if it is within this distance (fraction of the photo diagonal) of one already in.
    """
    name = normalize_color(color)
    if name is None or not shapes:
        return []
    if colors is None:
        colors = shape_colors(rgb, shapes)
    H, W = rgb.shape[:2]
    pts = np.array([np.mean(np.asarray(s["polygon"], float), axis=0) for s in shapes])
    in_band = (np.abs(pts[:, 0] / W - 0.5) <= center_band) if center_band else np.ones(len(shapes), bool)
    d_ref = _dist(colors, np.array(REFERENCE_LAB[name], float))

    seeds = np.flatnonzero((d_ref <= seed_dist) & in_band)
    if len(seeds) > MAX_SEED_SHARE * len(shapes):      # too loose: keep only the closest
        seeds = seeds[np.argsort(d_ref[seeds])][: max(3, int(MAX_SEED_SHARE * len(shapes) / 2))]
    if len(seeds) == 0:                                  # nothing close: start from the best match
        order = np.argsort(np.where(in_band, d_ref, d_ref + 1e3))
        seeds = order[:2]

    route_color = np.median(colors[seeds], axis=0)       # how this route looks in this photo
    d_route = _dist(colors, route_color, kL=3.0)
    match = ((d_route <= route_dist) & in_band)
    match[seeds] = True
    if not link:
        return _drop_volumes(shapes, sorted(int(i) for i in np.flatnonzero(match)))

    # Grow from the single best match through nearby matching holds.
    reach = link * np.hypot(H, W)
    start = int(seeds[np.argmin(d_route[seeds])])
    chosen, frontier = {start}, [start]
    while frontier:
        i = frontier.pop()
        near = np.hypot(*(pts - pts[i]).T) <= reach
        for j in np.flatnonzero(match & near):
            if int(j) not in chosen:
                chosen.add(int(j))
                frontier.append(int(j))
    return _drop_volumes(shapes, sorted(chosen))


def _drop_volumes(shapes: list[dict], chosen: list[int]) -> list[int]:
    """Drop chosen shapes that have other chosen holds on top of them: those are volumes
    (wall features), and the route's holds are the ones bolted onto them."""
    from .infer import containers
    inside = containers([shapes[i]["polygon"] for i in chosen])
    return [i for k, i in enumerate(chosen) if k not in inside]


SEARCH_DIST = 25.0   # loose: where to even look for the route's holds


def color_point_filter(rgb: np.ndarray, color: str, max_dist: float = SEARCH_DIST, reach_px: int = 24):
    """A function (x, y) -> bool: is there anything roughly the route's color near this point?
    Used to skip most of the photo when searching for holds, which makes it ~5x faster."""
    name = normalize_color(color)
    if name is None:
        return None
    s = 8  # check color on a 1/8-size copy of the photo
    small = cv2.resize(gray_world(rgb), (rgb.shape[1] // s, rgb.shape[0] // s), interpolation=cv2.INTER_AREA)
    lab = rgb2lab(small)
    ref = np.broadcast_to(np.array(REFERENCE_LAB[name], float), lab.shape)
    near = (deltaE_ciede2000(ref, lab, kL=2.0) <= max_dist).astype(np.uint8)
    r = max(1, reach_px // s)
    near = cv2.dilate(near, np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    h, w = near.shape
    return lambda x, y: bool(near[min(int(y) // s, h - 1), min(int(x) // s, w - 1)])


# Learning from a deletion: the user deleting an auto-selected hold usually means "that's
# another route". Holds that look more like the deleted ones than like the rest of the
# route are removed too. On the 40 sample routes, one delete cuts other-route picks from
# 56 to 22 (plain delete) with almost no loss of real route holds.
LOOKALIKE_MAX = 10.0    # color distance to a deleted hold to count as "looks like it"
LOOKALIKE_MARGIN = 2.0  # ...and it must be this much closer to the deleted hold than to the route


def lookalikes(rgb: np.ndarray, keep_polys: list, deleted_polys: list) -> list[int]:
    """Indices into keep_polys of holds that look like the deleted ones, not like the route."""
    if not keep_polys or not deleted_polys:
        return []
    shapes = [{"polygon": p} for p in list(keep_polys) + list(deleted_polys)]
    colors = shape_colors(rgb, shapes)
    kc, dc = colors[: len(keep_polys)], colors[len(keep_polys):]
    keep = list(range(len(keep_polys)))
    for _ in range(3):  # the route's own color is re-estimated as look-alikes drop out
        core = np.median(kc[keep], axis=0)
        d_core = _dist(kc[keep], core, kL=3.0)
        d_del = np.min([_dist(kc[keep], x, kL=3.0) for x in dc], axis=0)
        new = [i for i, a, b in zip(keep, d_del, d_core)
               if not (a < LOOKALIKE_MAX and a + LOOKALIKE_MARGIN < b)]
        if new == keep or not new:
            break
        keep = new
    return [i for i in range(len(keep_polys)) if i not in set(keep)]
