"""Load hand-labeled hold polygons from the Kaggle gym-hold dataset (VIA CSV format)."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "gym_holds"


@dataclass
class Hold:
    idx: int                 # index within its image
    polygon: np.ndarray      # (N, 2) int pixel coords (x, y)
    kind: str                # "hold" or "volume"
    route_id: str | None     # holds sharing a route_id are the same climb
    score: float = 1.0       # detector confidence (1.0 for hand labels)

    @property
    def center(self) -> tuple[float, float]:
        return tuple(self.polygon.mean(axis=0))


def load_holds(subset: str = "bh") -> dict[str, list[Hold]]:
    """Return {filename: [Hold, ...]} for every annotated image in a subset."""
    out: dict[str, list[Hold]] = {}
    with open(DATA / f"{subset}-annotation.csv") as f:
        for row in csv.DictReader(f):
            if row["region_count"] == "0":
                continue
            shape = json.loads(row["region_shape_attributes"])
            attrs = json.loads(row["region_attributes"] or "{}")
            holds = out.setdefault(row["filename"], [])
            holds.append(Hold(
                idx=len(holds),
                polygon=np.stack([shape["all_points_x"], shape["all_points_y"]], axis=1).astype(np.int32),
                kind=attrs.get("hold_type", "hold"),
                route_id=attrs.get("route_id") or None,
            ))
    return out


def image_path(subset: str, filename: str) -> Path:
    return DATA / subset / filename
