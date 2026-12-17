"""Plan a beta: the sequence of hand and foot placements that climbs a route.

Model (2D, in the plane of the wall, meters, y up):
  * A climber of height H with proportions from standard anthropometrics:
      arm reach (shoulder -> grip) 0.40 H, shoulder half-width 0.115 H,
      torso (pelvis -> shoulders) 0.30 H, hip half-width 0.085 H, leg (hip -> foot) 0.53 H.
  * A STANCE = where each limb is: a hand on a hold; a foot on a hold, smearing on the
    wall (no hold), or off the wall. A stance is possible if some pelvis position and
    torso lean puts every hand within arm's reach of its shoulder and every foot within
    leg's reach of its hip (feet below the hips, hands not far below the hips).
  * A stance's COST = strain (limbs near full stretch cost a lot) + balance (body's
    center outside the feet) + hold quality (hands on tiny holds, smears, crossing).
  * A MOVE changes ONE limb (static climbing, 3 points of contact). The planner finds
    the cheapest sequence of moves from the start (hands on the start hold(s)) to the
    goal (both hands matched on the finish), with Dijkstra's algorithm. Each position's
    cost is squared, so the plan avoids its hardest moments (like a climber would)
    rather than just minimizing the number of moves.
Scale: pixels -> meters is not in the photo; by default the finish is assumed to be
ROUTE_SPAN_M above the start (typical gym boulder). Override with px_per_m.
"""
import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

SMEAR, OFF = "smear", "off"
ROUTE_SPAN_M = 2.2   # assumed vertical distance start -> finish when the scale is unknown
MAX_HAND_MOVE = 1.3  # m: farthest a hand travels hold-to-hold in one move (hip -> overhead)
MAX_FOOT_MOVE = 1.0  # m: same for a foot
BIG_REACH = 1.0      # m: hand moves longer than this are flagged as a big reach
# How much body weight each foot can take (1 = a good foothold under the body). Whatever
# the feet don't carry, the arms must hold: that ARM LOAD is the main cost of a stance.
FOOT_SUPPORT = {"hold": 1.0, SMEAR: 0.25, OFF: 0.0}
ARM_LOAD_COST = 10.0  # cost of hanging fully on the arms, on typical holds
HAND_MOVE_COST = 1.0  # base cost of moving a hand
FOOT_MOVE_COST = 0.4  # moving a foot is much less effort: climbers do it all the time
BIG_REACH_COST = 1.5  # extra for a hand move longer than BIG_REACH
SMEAR_COST = 0.8     # extra per smear: much less secure than standing on a hold


class NoBeta(ValueError):
    """The route can't be climbed with static moves by this body (at this scale)."""


@dataclass
class Body:
    height: float = 1.75

    @property
    def arm(self): return 0.40 * self.height
    @property
    def shoulder(self): return 0.115 * self.height
    @property
    def torso(self): return 0.30 * self.height
    @property
    def hip(self): return 0.085 * self.height
    @property
    def leg(self): return 0.53 * self.height


@dataclass
class Hold:
    idx: int
    x: float       # meters, y up
    y: float
    size: float    # area relative to the route's median hold (1 = typical)
    role: str      # start / finish / hold


@dataclass
class Step:
    moved: str | None          # which limb moved ("left hand", ...), None for the start
    stance: tuple              # (LH, RH, LF, RF): hold index, "smear" or "off"
    pelvis: tuple              # where the hips are (m)
    cost: float
    notes: list = field(default_factory=list)


LIMBS = ("left hand", "right hand", "left foot", "right foot")


class Planner:
    def __init__(self, holds: list[Hold], body: Body = Body()):
        self.h = holds
        self.b = body
        self.pos = np.array([[h.x, h.y] for h in holds])
        self.cache: dict = {}
        ys = self.pos[:, 1]
        self.ymin, self.ymax = ys.min(), ys.max()

    # -------------------------------------------------------------- stance check
    def stance(self, s: tuple):
        """(cost, pelvis, lean) of the best body position for stance s, or None if impossible."""
        if s in self.cache:
            return self.cache[s]
        self.cache[s] = r = self._stance(s)
        return r

    def _stance(self, s):
        lh, rh, lf, rf = s
        b = self.b
        if lh == rh and self.h[lh].role != "finish" and self.h[lh].role != "start":
            match_pen = 0.3
        else:
            match_pen = 0.0
        if any(f == hnd for f in (lf, rf) for hnd in (lh, rh) if isinstance(f, int)):
            return None                                   # hand and foot on the same hold
        H = self.pos[[lh, rh]]
        feet = [f for f in (lf, rf) if isinstance(f, int)]
        F = self.pos[feet] if feet else np.zeros((0, 2))

        # Candidate pelvis positions and torso leans, all at once.
        lo_y = min(H[:, 1].min() - b.torso - b.arm, (F[:, 1].min() if len(F) else 9) + 0.25)
        hi_y = H[:, 1].max() + 0.1
        xs = np.arange(min(H[:, 0].min(), *(F[:, 0] if len(F) else [9])) - 0.6,
                       max(H[:, 0].max(), *(F[:, 0] if len(F) else [-9])) + 0.6, 0.04)
        ys_ = np.arange(lo_y, hi_y, 0.04)
        th = np.radians([-30, -15, 0, 15, 30])
        PX, PY, TH = np.meshgrid(xs, ys_, th, indexing="ij")
        PX, PY, TH = PX.ravel(), PY.ravel(), TH.ravel()
        ux, uy = np.sin(TH), np.cos(TH)          # torso direction (up)
        lx, ly = -np.cos(TH), np.sin(TH)         # toward the climber's left
        SX, SY = PX + b.torso * ux, PY + b.torso * uy
        shoulders = [(SX + b.shoulder * lx, SY + b.shoulder * ly), (SX - b.shoulder * lx, SY - b.shoulder * ly)]
        hips = [(PX + b.hip * lx, PY + b.hip * ly), (PX - b.hip * lx, PY - b.hip * ly)]

        ok = np.ones(PX.shape, bool)
        strain = np.zeros(PX.shape)
        for (hx, hy), (sx, sy) in zip(H, shoulders):
            d = np.hypot(hx - sx, hy - sy)
            ok &= (d <= b.arm) & (d >= 0.15) & (hy >= PY - 0.15)   # hands not far below the hips
            strain += (d / b.arm) ** 4
            strain += 1.5 * np.clip((sy - hy) / b.arm, 0, None)      # hand below the shoulder: pressing
        foot_x = []
        for f, (hx_, hy_) in zip((lf, rf), hips):
            if isinstance(f, int):
                fx, fy = self.pos[f]
                d = np.hypot(fx - hx_, fy - hy_)
                ok &= (d <= b.leg) & (d >= 0.30) & (fy <= PY + 0.15)   # feet below the hips
                strain += (d / b.leg) ** 4
                strain += 2.0 * np.clip((0.5 * b.leg - d) / (0.5 * b.leg), 0, None)  # legs bunched up
                strain += 2.0 * np.clip((fy - (PY - 0.25)) / 0.4, 0, None)         # high step
                foot_x.append(np.full(PX.shape, fx))
            elif f == SMEAR:                       # foot pressed on the wall below that hip
                foot_x.append(hx_)
        if not ok.any():
            return None

        # Balance: horizontal distance of the body's center outside the feet.
        cx = PX + 0.15 * ux
        if foot_x:
            fx = np.vstack(foot_x)
            out = np.maximum(fx.min(0) - cx, 0) + np.maximum(cx - fx.max(0), 0)
        else:
            out = np.full(PX.shape, 1.0)
        # Arm load: share of body weight the feet don't take (less when off-balance).
        support = sum(FOOT_SUPPORT["hold"] * min(1.0, 0.6 + 0.4 * self.h[f].size) if isinstance(f, int)
                      else FOOT_SUPPORT[f] for f in (lf, rf))
        feet_carry = np.minimum(1.0, 0.45 * support) * np.exp(-out / 0.25)
        arm_load = 1.0 - feet_carry
        grip = np.mean([np.sqrt(np.clip(self.h[hnd].size, 0.3, 3.0)) for hnd in (lh, rh)])
        cost = strain + ARM_LOAD_COST * arm_load ** 2 / grip + 0.5 * np.abs(TH)
        cost = np.where(ok, cost, np.inf)
        k = int(np.argmin(cost))

        extra = match_pen
        for hnd in (lh, rh):
            if self.h[hnd].size < 0.5:
                extra += 0.8                         # hand on a tiny hold
        for f in (lf, rf):
            extra += SMEAR_COST if f == SMEAR else 0.0
        if isinstance(lf, int) and lf == rf:
            extra += 0.5
        if self.pos[lh, 0] > self.pos[rh, 0] + 0.10:
            extra += 1.0                             # hands crossed
        if isinstance(lf, int) and isinstance(rf, int) and self.pos[lf, 0] > self.pos[rf, 0] + 0.10:
            extra += 0.5
        return float(cost[k] + extra), (float(PX[k]), float(PY[k])), float(np.degrees(TH[k]))

    # -------------------------------------------------------------- search
    def plan(self, max_states: int = 200_000):
        n = len(self.h)
        starts = [h.idx for h in self.h if h.role == "start"]
        finish = [h.idx for h in self.h if h.role == "finish"]
        if not starts or not finish:
            raise ValueError("route needs a start and a finish hold")
        fin = finish[0]
        foot_opts = list(range(n)) + [SMEAR, OFF]

        # Start: hands on the start hold(s) (left hand on the left one), best feet.
        if len(starts) >= 2:
            a, c = sorted(starts[:2], key=lambda i: self.pos[i, 0])
            hand_starts = [(a, c)]
        else:
            hand_starts = [(starts[0], starts[0])]
        begin = []
        for lh, rh in hand_starts:
            for lf, rf in itertools.product(foot_opts, foot_opts):
                r = self.stance((lh, rh, lf, rf))
                if r:
                    begin.append((0.5 * r[0] ** 2, (lh, rh, lf, rf)))
        if not begin:
            raise ValueError("no possible body position on the start holds")

        dist, prev, heap = {}, {}, []
        tie = itertools.count()   # heap tiebreaker: states mix ints and "smear"/"off"
        for c, s in begin:
            if c < dist.get(s, np.inf):
                dist[s] = c
                prev[s] = (None, None)
                heapq.heappush(heap, (c, next(tie), s))
        goal = None
        while heap and len(dist) < max_states:
            c, _, s = heapq.heappop(heap)
            if c > dist.get(s, np.inf):
                continue
            if s[0] == fin and s[1] == fin:
                goal = s
                break
            for limb in range(4):
                options = range(n) if limb < 2 else foot_opts
                for o in options:
                    if o == s[limb]:
                        continue
                    t = list(s)
                    t[limb] = o
                    t = tuple(t)
                    r = self.stance(t)
                    if r is None:
                        continue
                    # move cost: 1 per move + new stance cost + distance travelled
                    if isinstance(o, int) and isinstance(s[limb], int):
                        travel = float(np.hypot(*(self.pos[o] - self.pos[s[limb]])))
                        if travel > (MAX_HAND_MOVE if limb < 2 else MAX_FOOT_MOVE):
                            continue   # too far for one static move
                    else:
                        travel = 0.3
                    # Stance cost is SQUARED: one brutal position costs more than several easy
                    # ones, so the planner adds foot moves rather than hang off a bad stance.
                    nc = (c + (HAND_MOVE_COST if limb < 2 else FOOT_MOVE_COST) + 0.5 * r[0] ** 2 + 0.5 * travel
                          + (BIG_REACH_COST if limb < 2 and travel > BIG_REACH else 0.0))
                    if nc < dist.get(t, np.inf):
                        dist[t] = nc
                        prev[t] = (s, limb)
                        heapq.heappush(heap, (nc, next(tie), t))
        if goal is None:
            raise NoBeta("no sequence of static moves reaches the finish for this climber: "
                         "a reach is too long (it may need a dynamic move or a taller climber), "
                         "or the photo's scale is off")
        path = []
        s = goal
        while s is not None:
            p, limb = prev[s]
            r = self.stance(s)
            step = Step(LIMBS[limb] if limb is not None else None, s, r[1], r[0])
            if p is not None and limb is not None and isinstance(s[limb], int) and isinstance(p[limb], int):
                d = float(np.hypot(*(self.pos[s[limb]] - self.pos[p[limb]])))
                step.notes.append(f"{d:.2f} m")
                if limb < 2 and d > BIG_REACH:
                    step.notes.append("big reach: stand tall on your feet first")
            path.append(step)
            s = p
        return path[::-1]


# ------------------------------------------------------------------ helpers for photos
def holds_from_photo(polygons: list, roles: list, img_h: int, px_per_m: float | None = None):
    """Photo outlines -> planner holds (meters, y up), plus the px/m scale used."""
    pts = [np.asarray(p, float) for p in polygons]
    centers = np.array([p.mean(0) for p in pts])
    areas = np.array([_area(p) for p in pts])
    if px_per_m is None:
        sy = [c[1] for c, r in zip(centers, roles) if r == "start"]
        fy = [c[1] for c, r in zip(centers, roles) if r == "finish"]
        span_px = (np.mean(sy) - np.mean(fy)) if sy and fy else (centers[:, 1].max() - centers[:, 1].min())
        px_per_m = max(span_px, 1.0) / ROUTE_SPAN_M
    med = float(np.median(areas))
    holds = [Hold(i, c[0] / px_per_m, (img_h - c[1]) / px_per_m, a / med, r)
             for i, (c, a, r) in enumerate(zip(centers, areas, roles))]
    return holds, px_per_m


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
