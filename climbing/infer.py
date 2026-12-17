"""Start/finish detection, plus an (unused) height-based hand/foot rule.

The app uses guess_start_finish() only. infer_uses() below labels holds hand vs foot from
height alone; it was removed from the app because a route needs hand holds all the way up
and hand-vs-foot really depends on hold SHAPE. It is kept for scripts/eval_infer.py.

The user marks only START and FINISH holds; every other hold is a plain "hold".
Rules (calibrated on 103k labeled hand/foot holds from 8.8k easy Kilter climbs, see
scripts/eval_infer.py):

 1. Below the start holds -> FOOT. (99% of such holds are feet: your hands start on the
    start holds, so anything lower is for your feet.)
 2. Less than 15% of the way from the start height to the finish height -> FOOT.
    (Just above the start, 79% of holds are feet. 15% is the best cutoff: 87% accuracy.)
 3. Much smaller than the climb's typical hand hold (< 35% of the median area) -> FOOT.
    Foot chips are small; Kilter can't calibrate this (no sizes), so it's conservative.
 4. Otherwise -> HAND.

Heights use the photo's y axis, which grows DOWNWARD (larger y = lower on the wall).
"""
from dataclasses import dataclass

import numpy as np

FOOT_ZONE = 0.15        # fraction of the start->finish height that counts as "near the start"
SMALL_HOLD_RATIO = 0.35  # holds smaller than this x median hand-hold area are footholds


@dataclass
class Inferred:
    use: str | None      # "hand", "foot", or None (can't tell yet: no start hold marked)
    reason: str


def polygon_center_area(poly) -> tuple[float, float, float]:
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cross = x * ys - xs * y
    a = cross.sum() / 2
    if abs(a) < 1e-6:
        return float(x.mean()), float(y.mean()), 0.0
    cx = ((x + xs) * cross).sum() / (6 * a)
    cy = ((y + ys) * cross).sum() / (6 * a)
    return float(cx), float(cy), float(abs(a))


def infer_uses(roles: list[str], centers_y: list[float], areas: list[float]) -> list[Inferred]:
    """roles: "start" | "finish" | "hold" per hold. Returns one Inferred per hold."""
    roles = list(roles)
    y = np.asarray(centers_y, dtype=float)
    area = np.asarray(areas, dtype=float)
    out: list[Inferred] = []
    starts = [i for i, r in enumerate(roles) if r == "start"]
    finishes = [i for i, r in enumerate(roles) if r == "finish"]

    if not starts:
        return [Inferred(r if r in ("start", "finish") else None,
                         "mark the start hold(s) to sort hands from feet") for r in roles]

    start_y = float(np.mean(y[starts]))
    lowest_start = float(np.max(y[starts]))  # larger y = lower on the wall
    others = [i for i, r in enumerate(roles) if r == "hold"]
    if finishes:
        finish_y = float(np.mean(y[finishes]))
    else:  # no finish yet: use the highest hold on the route as the top
        finish_y = float(np.min(y)) if len(y) else start_y
    span = start_y - finish_y  # positive when the finish is above the start

    def progress(i: int) -> float:
        return (start_y - y[i]) / span if span > 1 else 0.0

    # Typical hand-hold size: median of holds clearly above the foot zone.
    upper = [i for i in others if y[i] < lowest_start and progress(i) >= FOOT_ZONE] + starts + finishes
    typical = float(np.median(area[upper])) if upper else 0.0

    for i, r in enumerate(roles):
        if r in ("start", "finish"):
            out.append(Inferred(r, f"marked as {r}"))
        elif y[i] > lowest_start:
            out.append(Inferred("foot", "below the start holds"))
        elif progress(i) < FOOT_ZONE:
            out.append(Inferred("foot", "low on the climb, just above the start"))
        elif typical and area[i] < SMALL_HOLD_RATIO * typical:
            out.append(Inferred("foot", "much smaller than the hand holds"))
        else:
            out.append(Inferred("hand", "above the start, hand-sized"))
    return out


START_HEIGHT = 0.31     # Kilter: start holds sit ~1/3 of the way up (feet on the kickboard below)
START_WINDOW = (0.12, 0.6)
PAIR_DY = 0.10          # a second start hold: at nearly the same height (fraction of route height)
PAIR_DX = 0.20          # ...and within this horizontal distance (fraction of route height)
PAIR_SIZE = 0.5         # ...and at least this big relative to the first start hold
TAPE_MIN = 0.02         # tape score (climbing/tape.py) that counts as "taped"
TAPE_MAX_HOLDS = 4      # trust tape only if it marks at most this many holds on the route
BIG_HOLD = 0.8          # start holds are at least this big vs the route's median (chips are feet)
VOLUME_SIZE = 10.0      # shapes this many times the median hold are volumes: never start/finish
                        # (on the sample routes real start/finish holds are at most ~7x)


def _pair(first, cands, x, height, size, span, prefer, y=None):
    if y is None:
        y = -height * span
    partners = [i for i in cands if i != first
                and abs(height[i] - height[first]) <= PAIR_DY
                and abs(x[i] - x[first]) <= PAIR_DX * span
                and abs(x[i] - x[first]) >= 0.5 * abs(y[i] - y[first])   # beside, not stacked
                and size[i] >= PAIR_SIZE * size[first]]
    return max(partners, key=prefer) if partners else None


def guess_start_finish(xs, ys, areas, tape=None, style="gym", exclude=()) -> list[str]:
    """Guess roles for a route's holds: "start", "finish" or "hold".

    tape: per-hold tape scores (climbing/tape.py). Gyms tape the start and finish holds,
        so when tape is found it decides: the lowest taped hold(s) start, the highest finish.
    exclude: holds that can't be start/finish (e.g. a volume with route holds on top of it).
    Without tape:
      finish = the highest hold (98% on Kilter);
      style "gym":    start = the LOWEST big hold, plus a big neighbor at the same height
                      (gym boulders start on the lowest hand-sized holds; small chips are feet);
      style "kilter": start = a big hold ~1/3 of the way up (Kilter's feet are the kickboard
                      rows below). Used by scripts/eval_start_finish.py.
    Photo y grows DOWNWARD.
    """
    n = len(ys)
    roles = ["hold"] * n
    if n == 0:
        return roles
    x, y, a = (np.asarray(v, dtype=float) for v in (xs, ys, areas))
    low, top = float(np.max(y)), float(np.min(y))
    span = max(low - top, 1.0)
    height = (low - y) / span                      # 0 = lowest hold, 1 = highest
    size = a / max(float(np.median(a)), 1e-6)      # 1 = typical hold on this route

    size0 = a / max(float(np.median(a)), 1e-6)
    ok = [i for i in range(n) if i not in set(exclude) and size0[i] < VOLUME_SIZE] or list(range(n))
    taped = [i for i in ok if tape is not None and tape[i] >= TAPE_MIN]
    if not 1 <= len(taped) <= TAPE_MAX_HOLDS:
        taped = []   # tape marks only a few holds (start(s) + finish); many hits = noise, ignore
    top_taped = [i for i in taped if height[i] >= 0.6]
    finish = min(top_taped, key=lambda i: y[i]) if top_taped else min(ok, key=lambda i: y[i])
    roles[finish] = "finish"
    if n < 3:
        if n == 2:
            roles[1 - finish] = "start"
        return roles

    big = [i for i in ok if i != finish and height[i] < 0.6 and size[i] >= BIG_HOLD]
    low_taped = [i for i in taped if i != finish and height[i] < 0.6]
    if low_taped:
        first = max(low_taped, key=lambda i: y[i])           # lowest taped hold
        roles[first] = "start"
        # Its partner (two-hand starts) need not show tape: often one strip marks both.
        mate = _pair(first, sorted(set(big) | set(low_taped)), x, height, size, span,
                     prefer=lambda i: (tape[i], size[i]))
        if mate is not None:
            roles[mate] = "start"
        return roles

    if style == "gym":
        cands = big or [i for i in ok if i != finish]
        first = max(cands, key=lambda i: y[i])                # lowest big hold
        roles[first] = "start"
        mate = _pair(first, cands, x, height, size, span, prefer=lambda i: size[i])
        if mate is not None:
            roles[mate] = "start"
        return roles

    # Kilter style
    cands = [i for i in range(n) if i != finish and START_WINDOW[0] <= height[i] <= START_WINDOW[1]]
    if not cands:
        cands = [int(np.argmin([abs(h - START_HEIGHT) if i != finish else 9 for i, h in enumerate(height)]))]
    score = {i: -abs(height[i] - START_HEIGHT) / 0.15 + 0.5 * np.log(np.clip(size[i], 0.25, 4)) for i in cands}
    first = max(cands, key=score.get)
    roles[first] = "start"
    mate = _pair(first, cands, x, height, size, span, prefer=score.get)
    if mate is not None:
        roles[mate] = "start"
    return roles


VOLUME_MIN = 4.0        # a volume is at least this many times the median hold's area


def containers(polygons: list) -> set[int]:
    """Indices of volumes: big shapes (>= VOLUME_MIN x the median hold) with another shape's
    center inside them. The size check matters: a tape strip picked up as a tiny "hold" can
    sit inside a normal hold's outline, and that hold must not be mistaken for a volume."""
    import cv2
    stats = [polygon_center_area(p) for p in polygons]
    centers = [s[:2] for s in stats]
    areas = np.array([s[2] for s in stats]) if stats else np.zeros(0)
    median = float(np.median(areas)) if len(areas) else 0.0
    out = set()
    for i, p in enumerate(polygons):
        if areas[i] < VOLUME_MIN * median:
            continue
        c = np.asarray(p, np.float32).reshape(-1, 1, 2)
        if any(j != i and cv2.pointPolygonTest(c, (float(cx), float(cy)), False) > 0
               for j, (cx, cy) in enumerate(centers)):
            out.add(i)
    return out


def guess_from_polygons(holds: list[dict], rgb=None) -> list[str]:
    """holds: [{"polygon": ...}]. Pass the photo (rgb) to use tape marks."""
    polys = [h["polygon"] for h in holds]
    stats = [polygon_center_area(p) for p in polys]
    tape = None
    if rgb is not None:
        from .tape import tape_scores
        tape = tape_scores(rgb, polys)
    return guess_start_finish([s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats],
                              tape=tape, exclude=containers(polys))


def infer_from_polygons(holds: list[dict]) -> list[Inferred]:
    """holds: [{"role": ..., "polygon": [[x, y], ...]}, ...] in photo pixels."""
    stats = [polygon_center_area(h["polygon"]) for h in holds]
    return infer_uses([h["role"] for h in holds], [s[1] for s in stats], [s[2] for s in stats])
