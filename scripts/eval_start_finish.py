"""Score start/finish guessing on the labeled Kilter climbs (data/easy_climbs.json).

Kilter has no hold sizes (all equal here), so this measures the position rules only.
Also reports the knock-on effect: hand/foot accuracy when the GUESSED start is used.

Usage: .venv/bin/python scripts/eval_start_finish.py [--sweep]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import climbing.infer as inf  # noqa: E402


def evaluate(climbs) -> dict:
    fin = start_any = start_exact = 0
    hf_right = hf_total = 0
    for c in climbs:
        hs = c["holds"]
        xs = [h["x"] for h in hs]
        ys = [-h["y"] for h in hs]           # Kilter y grows upward; photos grow downward
        guess = inf.guess_start_finish(xs, ys, [1.0] * len(hs), style="kilter")
        true_start = {i for i, h in enumerate(hs) if h["role"] == "start"}
        true_finish = {i for i, h in enumerate(hs) if h["role"] == "finish"}
        g_start = {i for i, r in enumerate(guess) if r == "start"}
        g_finish = {i for i, r in enumerate(guess) if r == "finish"}
        fin += bool(g_finish & true_finish)
        start_any += bool(g_start & true_start)
        start_exact += g_start == true_start
        for h, r in zip(hs, inf.infer_uses(guess, ys, [1.0] * len(hs))):
            if h["role"] in ("hand", "foot"):
                hf_total += 1
                hf_right += r.use == h["role"]
    n = len(climbs)
    return dict(finish=fin / n, start_any=start_any / n, start_exact=start_exact / n, hand_foot=hf_right / hf_total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="try other settings")
    args = ap.parse_args()
    climbs = [c for c in json.loads((ROOT / "data" / "easy_climbs.json").read_text())["climbs"]
              if any(h["role"] == "start" for h in c["holds"]) and any(h["role"] == "finish" for h in c["holds"])]
    print(f"{len(climbs)} Kilter climbs")
    if args.sweep:
        best = None
        for sh, dy, dx in itertools.product([0.25, 0.31, 0.37], [0.04, 0.06, 0.1], [0.2, 0.3, 0.4]):
            inf.START_HEIGHT, inf.PAIR_DY, inf.PAIR_DX = sh, dy, dx
            r = evaluate(climbs)
            print(f"  height {sh} pair dy {dy} dx {dx}: start exact {r['start_exact']:.0%}  "
                  f"start overlap {r['start_any']:.0%}  hand/foot {r['hand_foot']:.1%}")
            if best is None or r["start_exact"] > best[0]["start_exact"]:
                best = (r, (sh, dy, dx))
        print("best:", best[1])
        return
    r = evaluate(climbs)
    print(f"  finish = a true finish hold:           {r['finish']:.0%}")
    print(f"  start guess includes a true start:     {r['start_any']:.0%}")
    print(f"  start guess exactly right (all holds): {r['start_exact']:.0%}")
    print(f"  hand/foot accuracy using guessed start: {r['hand_foot']:.1%}  (86.4% with the true start)")


if __name__ == "__main__":
    main()
