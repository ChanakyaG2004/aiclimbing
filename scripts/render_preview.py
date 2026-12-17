"""Render climbs from data/easy_climbs.json as SVG wall diagrams.

Usage: python3 scripts/render_preview.py [N]   (writes data/previews/*.svg)
"""
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"start": "#22c55e", "hand": "#06b6d4", "finish": "#d946ef", "foot": "#f59e0b"}
X0, X1, Y0, Y1 = -24, 168, 0, 180  # board bounds in kilter units
S = 4  # px per unit


def svg(climb: dict, positions: list) -> str:
    w, h = (X1 - X0) * S, (Y1 - Y0) * S
    px = lambda x: (x - X0) * S
    py = lambda y: (Y1 - y) * S  # flip: kilter y grows upward
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h + 40}">',
           f'<rect width="{w}" height="{h + 40}" fill="#2b2b2b"/>']
    out += [f'<circle cx="{px(x)}" cy="{py(y)}" r="5" fill="#555"/>' for x, y in positions]
    for hd in climb["holds"]:
        out.append(f'<circle cx="{px(hd["x"])}" cy="{py(hd["y"])}" r="12" fill="none" '
                   f'stroke="{COLORS[hd["role"]]}" stroke-width="4"/>')
    title = f'{climb["name"]} | {climb["grade"]} @ {climb["wall_angle_deg"]}° | beta video: {climb["has_beta_video"]}'
    out.append(f'<text x="10" y="{h + 28}" fill="#fff" font-family="sans-serif" font-size="20">{escape(title)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    data = json.loads((ROOT / "data" / "easy_climbs.json").read_text())
    outdir = ROOT / "data" / "previews"
    outdir.mkdir(exist_ok=True)
    picks = [c for c in data["climbs"] if c["grade"] == "V0"][: n // 2] + \
            [c for c in data["climbs"] if c["grade"] == "V1"][: n - n // 2]
    for c in picks:
        f = outdir / f'{c["grade"]}_{c["id"].split("@")[0][:8]}.svg'
        f.write_text(svg(c, data["board"]["hold_positions"]))
        print(f.relative_to(ROOT))


if __name__ == "__main__":
    main()
