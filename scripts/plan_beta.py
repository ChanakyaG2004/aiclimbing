"""Plan and print a beta for a sample route.

Usage: .venv/bin/python scripts/plan_beta.py 20 [--auto] [--height 1.75] [--px-per-m N]
       .venv/bin/python scripts/plan_beta.py --photo 00823dde9862      (a photo from the app)
  sample, default: plan on the route's hand-labeled holds (isolates the planner from selection errors)
  sample --auto:   plan on the holds auto-select finds, like the app would
  --photo ID:      plan on the holds (and start/finish) saved for that photo in the app
Writes data/betas/<NN>.json and data/betas/<NN>_holds.jpg (holds numbered bottom to top).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.beta import OFF, SMEAR, Body, NoBeta, Planner, holds_from_photo  # noqa: E402
from climbing.color import load_rgb  # noqa: E402
from climbing.infer import guess_from_polygons  # noqa: E402

OUT = ROOT / "data" / "betas"


def describe(h, holds, number):
    xs = [o.x for o in holds]
    third = (h.x - min(xs)) / max(max(xs) - min(xs), 1e-6)
    side = "left" if third < 0.33 else "right" if third > 0.67 else "middle"
    size = "big" if h.size >= 2 else "small" if h.size <= 0.5 else "medium"
    return f"hold {number} ({size}, {side})"


def limb_place(v, holds, num):
    if v == SMEAR:
        return "smearing on the wall (no foothold)"
    if v == OFF:
        return "off the wall"
    return describe(holds[v], holds, num[v])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", nargs="?")
    ap.add_argument("--photo", help="app photo id (data/climbs/<id>.json)")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--height", type=float, default=1.75, help="climber height in meters")
    ap.add_argument("--px-per-m", type=float, default=None)
    args = ap.parse_args()

    if args.photo:
        climb = json.loads((ROOT / "data/climbs" / f"{args.photo}.json").read_text())
        rgb = load_rgb(ROOT / "data/uploads" / f"{args.photo}.jpg")
        polys = [h["polygon"] for h in climb["holds"]]
        roles = [h["role"] for h in climb["holds"]]
        color = (climb.get("name") or "route").lower().replace(" route", "")
        r = {"file": args.photo, "color": color}
        tag = args.photo
    else:
        meta = {r["file"][:2]: r for r in json.loads((ROOT / "data/route_samples/sources.json").read_text())["routes"]}
        r = meta[args.sample.zfill(2)]
        tag = r["file"][:2]
        rgb = load_rgb(ROOT / "data/route_samples" / r["file"])
    if args.photo:
        pass
    elif args.auto:
        from climbing.autoselect import color_point_filter, select_route
        from climbing.segment import Segmenter
        seg = Segmenter()
        seg.set_image("p", rgb)
        shapes = seg.find_all("p", grid=80, point_filter=color_point_filter(rgb, r["color"]))
        polys = [shapes[i]["polygon"] for i in select_route(rgb, shapes, r["color"])]
    else:
        polys = r["true_holds"]
    if not args.photo:
        roles = guess_from_polygons([{"polygon": p} for p in polys], rgb)
    holds, ppm = holds_from_photo(polys, roles, rgb.shape[0], args.px_per_m)

    # Number holds bottom to top, as on the image.
    order = sorted(range(len(holds)), key=lambda i: holds[i].y)
    num = {i: k + 1 for k, i in enumerate(order)}
    y0 = min(h.y for h in holds)

    body = Body(args.height)
    try:
        path = Planner(holds, body).plan()
    except NoBeta as e:
        print(f"{tag} ({r['color']}), climber {args.height:.2f} m, scale {ppm:.0f} px/m: {e}")
        return

    print(f"{'Photo' if args.photo else 'Sample'} {tag} — {r['color']} route, {len(holds)} holds, climber {args.height:.2f} m, "
          f"scale {ppm:.0f} px/m ({'assumed: finish %.1f m above start' % 2.2 if args.px_per_m is None else 'given'})")
    print("Holds (bottom to top): " + "; ".join(
        f"{num[i]}={describe(holds[i], holds, num[i]).split(' (')[1][:-1]}, {holds[i].y - y0:.2f} m up"
        f"{' START' if holds[i].role == 'start' else ' FINISH' if holds[i].role == 'finish' else ''}" for i in order))
    print()
    steps_out = []
    for k, st in enumerate(path):
        lh, rh, lf, rf = st.stance
        where = {LIMB: limb_place(v, holds, num) for LIMB, v in zip(("LH", "RH", "LF", "RF"), st.stance)}
        if st.moved is None:
            print("START POSITION")
            for name, key in (("Left hand", "LH"), ("Right hand", "RH"), ("Left foot", "LF"), ("Right foot", "RF")):
                print(f"   {name:11s} {where[key]}")
        else:
            key = {"left hand": "LH", "right hand": "RH", "left foot": "LF", "right foot": "RF"}[st.moved]
            print(f"Move {k:2d}: {st.moved:10s} -> {where[key]}" + (f"   [{'; '.join(st.notes)}]" if st.notes else ""))
        steps_out.append({"moved": st.moved, "stance": [v if isinstance(v, str) else num[v] for v in st.stance],
                          "hips_m": [round(st.pelvis[0], 2), round(st.pelvis[1] - y0, 2)], "cost": round(st.cost, 2),
                          "notes": st.notes})
    end = path[-1].stance
    print("\nEND POSITION")
    for name, v in zip(("Left hand", "Right hand", "Left foot", "Right foot"), end):
        print(f"   {name:11s} {limb_place(v, holds, num)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps({
        "sample": r["file"], "color": r["color"], "px_per_m": ppm, "climber_height_m": args.height,
        "holds": [{"number": num[i], "x_m": round(holds[i].x, 3), "y_m": round(holds[i].y - y0, 3),
                   "size": round(holds[i].size, 2), "role": holds[i].role, "polygon": polys[i]} for i in order],
        "steps": steps_out}, indent=1))
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for i in order:
        p = np.asarray(polys[i], np.int32)
        col = {"start": (60, 230, 60), "finish": (230, 60, 230)}.get(holds[i].role, (255, 255, 255))
        cv2.polylines(img, [p], True, col, 4)
        x, y, w, h = cv2.boundingRect(p)
        lx = x + w + 8 if x + w + 60 < img.shape[1] else x - 50   # keep the label on the photo
        cv2.putText(img, str(num[i]), (lx, y + h // 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 9)
        cv2.putText(img, str(num[i]), (lx, y + h // 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
    cv2.imwrite(str(OUT / f"{tag}_holds.jpg"), img)


if __name__ == "__main__":
    main()
