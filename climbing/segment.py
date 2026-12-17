"""Click-to-outline holds with Segment Anything 2.1 (pretrained by Meta, Apache-2.0; no training).

    seg = Segmenter()
    seg.set_image(photo_id, rgb)          # ~1 s: encodes the photo once
    cands = seg.outline(photo_id, x, y)   # ~50 ms per click: candidate outlines, best first

Each candidate is {"polygon": [[x, y], ...], "score": float, "area": int}.
SAM returns 3 nested guesses per click (part of a hold / the hold / hold + surroundings),
which lets the user step "smaller" / "larger" when the first guess is wrong.
"""
import threading
from collections import OrderedDict

import cv2
import numpy as np
import torch

MODEL_ID = "facebook/sam2.1-hiera-small"


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def mask_to_polygon(mask: np.ndarray, x: float, y: float, max_points: int = 120) -> list | None:
    """Outline of the mask's connected piece that contains (or is nearest to) the click."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    xi, yi = int(round(x)), int(round(y))
    lab = labels[min(max(yi, 0), mask.shape[0] - 1), min(max(xi, 0), mask.shape[1] - 1)]
    if lab == 0:  # click fell just outside the mask: take the closest piece
        ys, xs = np.nonzero(labels)
        k = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
        lab = labels[ys[k], xs[k]]
    piece = (labels == lab).astype(np.uint8)
    contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    eps = 0.5
    approx = cv2.approxPolyDP(c, eps, True)
    while len(approx) > max_points:  # simplify until the outline is light enough to send
        eps *= 1.5
        approx = cv2.approxPolyDP(c, eps, True)
    if len(approx) < 3:
        return None
    return approx.reshape(-1, 2).astype(int).tolist()


class Segmenter:
    def __init__(self, model_id: str = MODEL_ID, cache_size: int = 4):
        from transformers import Sam2Model, Sam2Processor
        self.device = _device()
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()
        self._cache: OrderedDict = OrderedDict()   # photo_id -> (embeddings, original_size)
        self._cache_size = cache_size
        self._lock = threading.Lock()              # one GPU job at a time

    @torch.no_grad()
    def set_image(self, key: str, rgb: np.ndarray) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return
            inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
            emb = self.model.get_image_embeddings(inputs["pixel_values"])
            self._cache[key] = (emb, inputs["original_sizes"].cpu())
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def has_image(self, key: str) -> bool:
        return key in self._cache

    @torch.no_grad()
    def find_all(self, key: str, grid: int = 40, batch: int = 64, min_score: float = 0.7,
                 min_frac: float = 3e-5, max_frac: float = 0.06, dedupe_iou: float = 0.5,
                 large_covers: bool = True, point_filter=None,
                 cover_max_frac: float = 0.01) -> list[dict]:
        """Outline every hold-like object in the photo ("segment everything").

        Clicks a grid of points (`grid` along the long side), skipping points already
        covered by something found earlier, including big wall regions, which is what
        makes this fast: one click on bare wall covers a large area. `point_filter(x, y)`
        can skip points up front (e.g. ones nowhere near the route's color). Keeps shapes
        between `min_frac` and `max_frac` of the photo, removes duplicates.
        Returns [{"polygon", "x", "y", "score", "area"}] in photo pixels.
        """
        with self._lock:
            emb, original_sizes = self._cache[key]
            H, W = (int(v) for v in original_sizes[0])
            S = 4                                        # work at 1/4 resolution while searching
            h4, w4 = H // S, W // S
            small_size = torch.tensor([[h4, w4]])
            n_x = grid if W >= H else max(2, round(grid * W / H))
            n_y = grid if H > W else max(2, round(grid * H / W))
            xs = (np.arange(n_x) + 0.5) * W / n_x
            ys = (np.arange(n_y) + 0.5) * H / n_y
            points = [(x, y) for y in ys for x in xs]
            if point_filter is not None:
                points = [(x, y) for x, y in points if point_filter(x, y)]

            covered = np.zeros((h4, w4), bool)
            found = []                                    # (score, mask4, low_res_logits, x, y)
            while points:
                todo = [(x, y) for x, y in points if not covered[min(int(y / S), h4 - 1), min(int(x / S), w4 - 1)]]
                if not todo:
                    break
                chunk, points = todo[:batch], todo[batch:]
                pts = self.processor(input_points=[[[[float(x), float(y)]] for x, y in chunk]],
                                     input_labels=[[[1]] * len(chunk)], original_sizes=original_sizes,
                                     return_tensors="pt").to(self.device)
                out = self.model(image_embeddings=emb, input_points=pts["input_points"],
                                 input_labels=pts["input_labels"], multimask_output=True)
                all_scores = out.iou_scores[0].float()               # (N, 3)
                best = all_scores.argmax(dim=1)                      # most confident guess per point
                idx = torch.arange(len(chunk), device=best.device)
                logits = out.pred_masks[0][idx, best].float().cpu()  # (N, 256, 256)
                scores = all_scores[idx, best].cpu().numpy()
                masks4 = self.processor.post_process_masks(logits[None, :, None], small_size)[0][:, 0].numpy()
                for i, (x, y) in enumerate(chunk):
                    m = masks4[i]
                    frac = m.mean()
                    if frac == 0:
                        continue
                    keep = scores[i] >= min_score and min_frac <= frac <= max_frac
                    # Skip later points inside this shape, except inside big shapes like
                    # volumes: holds are often bolted ON a volume and must still be found.
                    if (keep and frac <= cover_max_frac) or (large_covers and frac > max_frac):
                        covered |= m
                    if keep:
                        found.append((float(scores[i]), m, logits[i], x, y))

            # Remove duplicates: keep the higher-scoring shape when two overlap a lot.
            found.sort(key=lambda f: -f[0])
            kept = []
            for f in found:
                if all((f[1] & k[1]).sum() / max((f[1] | k[1]).sum(), 1) < dedupe_iou for k in kept):
                    kept.append(f)

        # Full-resolution outlines for the keepers.
        results = []
        for i in range(0, len(kept), 32):
            part = kept[i:i + 32]
            full = self.processor.post_process_masks(
                torch.stack([k[2] for k in part])[None, :, None], original_sizes)[0][:, 0].numpy()
            for (score, _, _, x, y), m in zip(part, full):
                poly = mask_to_polygon(m, x, y)
                if poly:
                    results.append({"polygon": poly, "x": int(x), "y": int(y), "score": score,
                                    "area": int(cv2.contourArea(np.array(poly, np.float32)))})
        return results

    @torch.no_grad()
    def outline(self, key: str, x: float, y: float) -> list[dict]:
        with self._lock:
            emb, original_sizes = self._cache[key]
            self._cache.move_to_end(key)
            pts = self.processor(input_points=[[[[float(x), float(y)]]]], input_labels=[[[1]]],
                                 original_sizes=original_sizes, return_tensors="pt").to(self.device)
            out = self.model(image_embeddings=emb, input_points=pts["input_points"],
                             input_labels=pts["input_labels"], multimask_output=True)
            masks = self.processor.post_process_masks(out.pred_masks.cpu(), original_sizes)[0][0]
            scores = out.iou_scores[0, 0].float().cpu().numpy()
        cands = []
        for m, s in zip(masks.numpy(), scores):
            poly = mask_to_polygon(m, x, y)
            if poly:
                cands.append({"polygon": poly, "score": float(s),
                              "area": int(cv2.contourArea(np.array(poly, np.float32)))})
        cands.sort(key=lambda c: -c["score"])
        return cands
