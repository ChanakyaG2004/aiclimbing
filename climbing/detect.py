"""Automatic hold detection: photo in, list of Hold polygons out.

The returned Hold objects are the same type the color module uses, so the full
pipeline is:  detect_holds(photo) -> user taps one -> color.find_route(...)
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .annotations import Hold

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "holds-seg.pt"


@lru_cache(maxsize=2)
def _model(weights: str):
    from ultralytics import YOLO  # imported lazily: heavy
    return YOLO(weights)


def detect_holds(rgb: np.ndarray, weights: Path = DEFAULT_WEIGHTS, conf: float = 0.25,
                 imgsz: int = 1024, device: str | None = None) -> list[Hold]:
    """Run the segmentation model on an RGB image; polygons are in original pixel coords."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # ultralytics expects BGR numpy arrays
    res = _model(str(weights)).predict(bgr, conf=conf, imgsz=imgsz, max_det=600,
                                       retina_masks=True, verbose=False, device=device)[0]
    holds: list[Hold] = []
    if res.masks is None:
        return holds
    for poly, score in zip(res.masks.xy, res.boxes.conf.tolist()):
        if len(poly) < 3:
            continue
        holds.append(Hold(idx=len(holds), polygon=np.round(poly).astype(np.int32),
                          kind="hold", route_id=None, score=float(score)))
    return holds


def hold_at(holds: list[Hold], x: float, y: float) -> int | None:
    """Index of the hold under a tap; falls back to the nearest hold within 40 px."""
    best, best_d = None, 40.0
    for h in holds:
        d = cv2.pointPolygonTest(h.polygon.reshape(-1, 1, 2).astype(np.float32), (float(x), float(y)), True)
        if d >= 0:
            return h.idx
        if -d < best_d:
            best, best_d = h.idx, -d
    return best
