"""Check hand/foot inference against the labeled Kilter climbs (data/easy_climbs.json).

Kilter has no hold sizes, so this measures the height rules only (all areas equal,
which switches off the small-hold rule).

Usage: .venv/bin/python scripts/eval_infer.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climbing.infer import infer_uses  # noqa: E402


def main() -> None:
    climbs = json.loads((ROOT / "data" / "easy_climbs.json").read_text())["climbs"]
    right = total = 0
    feet_right = feet = hands_right = hands = 0
    per_climb = []
    for c in climbs:
        hs = c["holds"]
        roles = [h["role"] if h["role"] in ("start", "finish") else "hold" for h in hs]
        ys = [-h["y"] for h in hs]  # Kilter y grows upward; photos grow downward
        result = infer_uses(roles, ys, [1.0] * len(hs))
        ok = n = 0
        for h, r in zip(hs, result):
            if h["role"] not in ("hand", "foot"):
                continue
            n += 1
            ok += r.use == h["role"]
            if h["role"] == "foot":
                feet += 1
                feet_right += r.use == "foot"
            else:
                hands += 1
                hands_right += r.use == "hand"
        if n:
            per_climb.append(ok / n)
            right += ok
            total += n
    per_climb = np.array(per_climb)
    print(f"{len(per_climb)} climbs, {total} hand/foot holds")
    print(f"  accuracy {right / total:.1%}   feet found {feet_right / feet:.0%}   hands kept {hands_right / hands:.0%}")
    print(f"  climbs fully correct {np.mean(per_climb == 1):.0%};  climbs >= 80% correct {np.mean(per_climb >= .8):.0%}")


if __name__ == "__main__":
    main()
