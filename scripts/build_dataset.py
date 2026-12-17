"""Extract easy (V0/V1) Kilter Board boulders into a clean JSON dataset.

Source: Hugging Face dataset Vilin97/KilterBoard (MIT), originally from the
Kilter Board app via BoardLib. Download with:
    curl -L -o data/raw/kilter_splits.sqlite \
      https://huggingface.co/datasets/Vilin97/KilterBoard/resolve/main/kilter_splits.sqlite

Coordinates are Kilter board units (~1 inch); x grows right, y grows UP.

Usage: python3 scripts/build_dataset.py [--min-ascents 5]
"""
import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "raw" / "kilter_splits.sqlite"
OUT = ROOT / "data" / "easy_climbs.json"

# Kilter (product 1) placement roles.
ROLE_NAMES = {12: "start", 13: "hand", 14: "finish", 15: "foot"}
FRAME_RE = re.compile(r"p(\d+)r(\d+)")


def v_grade(difficulty: float) -> str | None:
    """Kilter difficulty -> V grade. Kilter has nothing listed below 4a/V0."""
    d = round(difficulty)
    if 10 <= d <= 12:
        return "V0"
    if 13 <= d <= 14:
        return "V1"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ascents", type=int, default=5,
                    help="drop climbs logged by fewer people (grade too noisy)")
    args = ap.parse_args()

    con = sqlite3.connect(DB)
    placement_xy = {
        pid: (x, y)
        for pid, x, y in con.execute(
            "SELECT p.id, h.x, h.y FROM placements p JOIN holes h ON h.id = p.hole_id "
            "WHERE p.layout_id = 1"
        )
    }

    rows = con.execute(
        """
        SELECT uuid, name, angle, difficulty_numeric, boulder_grade,
               ascensionist_count, quality_average, setter_username,
               frames, beta_links, is_nomatch, description
        FROM (SELECT * FROM kilter_train UNION ALL SELECT * FROM kilter_val
              UNION ALL SELECT * FROM kilter_test)
        WHERE difficulty_numeric < 14.5 AND ascensionist_count >= ?
        """,
        (args.min_ascents,),
    )

    climbs, skipped = [], Counter()
    for (uuid, name, angle, diff, kgrade, ascents, quality, setter,
         frames, beta_links, nomatch, desc) in rows:
        grade = v_grade(diff)
        if grade is None:
            skipped["grade"] += 1
            continue
        holds, ok = [], True
        for pid, rid in FRAME_RE.findall(frames or ""):
            pid, rid = int(pid), int(rid)
            if rid not in ROLE_NAMES or pid not in placement_xy:
                ok = False
                break
            x, y = placement_xy[pid]
            holds.append({"x": x, "y": y, "role": ROLE_NAMES[rid]})
        roles = Counter(h["role"] for h in holds)
        if not ok:
            skipped["unknown hold/role"] += 1
            continue
        if not (1 <= roles["start"] <= 2) or not (1 <= roles["finish"] <= 2):
            skipped["bad start/finish count"] += 1
            continue
        links = [l for l in (beta_links or "").split("|") if l.startswith("http")]
        climbs.append({
            "id": f"{uuid}@{int(angle)}",
            "name": name,
            "grade": grade,
            "kilter_grade": kgrade,
            "difficulty": round(diff, 2),
            "wall_angle_deg": int(angle),
            "ascents": int(ascents),
            "quality": round(quality or 0, 2),
            "setter": setter,
            "no_match": bool(nomatch),
            "description": desc or "",
            "has_beta_video": bool(links),
            "beta_links": links,
            "holds": holds,
        })

    climbs.sort(key=lambda c: (c["grade"], -c["ascents"]))
    board = {
        "name": "Kilter Board Original, 12x12 home layout",
        "units": "kilter board units (~1 inch); y grows upward",
        "hold_positions": sorted(set(placement_xy.values())),
    }
    OUT.write_text(json.dumps({"source": "huggingface.co/datasets/Vilin97/KilterBoard (MIT)",
                               "board": board, "climbs": climbs}, indent=1))

    by = Counter((c["grade"], c["has_beta_video"]) for c in climbs)
    print(f"wrote {len(climbs)} climbs -> {OUT.relative_to(ROOT)}")
    for g in ("V0", "V1"):
        print(f"  {g}: {by[(g, True)] + by[(g, False)]} total, {by[(g, False)]} without beta video")
    print("  skipped:", dict(skipped))


if __name__ == "__main__":
    main()
