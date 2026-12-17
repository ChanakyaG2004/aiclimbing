"""Find all holds on a route by color: the user taps one hold, we return the rest.

Pipeline:
  1. hold_pixels(): the Lab pixels inside each hold (polygon shrunk a bit so we
     don't sample the wall behind its edge).
  2. pairwise_distance(): an NxN color-distance matrix between holds, using one
     of several descriptors (see METHODS).
  3. find_route(): keep every hold within a threshold of the tapped hold.
"""
import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

from .annotations import Hold


def load_rgb(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def gray_world(rgb: np.ndarray) -> np.ndarray:
    """Simple white balance: scale channels so the image averages to neutral gray."""
    f = rgb.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


def hold_pixels(rgb: np.ndarray, holds: list[Hold], erode_px: int = 3,
                white_balance: bool = True) -> list[np.ndarray]:
    """Lab pixels (M, 3) inside each hold."""
    if white_balance:
        rgb = gray_world(rgb)
    lab = rgb2lab(rgb).astype(np.float32)
    H, W = lab.shape[:2]
    kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    out = []
    for h in holds:
        poly = np.clip(h.polygon, 0, [W - 1, H - 1]).astype(np.int32)  # labels can overrun the edge
        x, y, w, hgt = cv2.boundingRect(poly)
        mask = np.zeros((hgt, w), np.uint8)
        cv2.fillPoly(mask, [poly - [x, y]], 1)
        eroded = cv2.erode(mask, kernel)
        if eroded.sum() >= 20:
            mask = eroded
        px = lab[y:y + hgt, x:x + w][mask.astype(bool)]
        out.append(px if len(px) else np.zeros((1, 3), np.float32))
    return out


def median_color(px: np.ndarray) -> np.ndarray:
    """Robust single color. For colorful holds, use only the more saturated half
    of the pixels, which drops chalk-whitened and shadowed areas."""
    chroma = np.hypot(px[:, 1], px[:, 2])
    if np.median(chroma) > 15:
        px = px[chroma >= np.median(chroma)]
    return np.median(px, axis=0)


# 2D histogram over the (a*, b*) color plane + a coarse lightness histogram.
AB_BINS = np.linspace(-80, 80, 17)
L_BINS = np.linspace(0, 100, 6)


def color_histogram(px: np.ndarray) -> np.ndarray:
    ab, _, _ = np.histogram2d(px[:, 1], px[:, 2], bins=[AB_BINS, AB_BINS])
    ab = cv2.GaussianBlur(ab.astype(np.float32), (3, 3), 0).ravel()  # tolerate small hue shifts
    lh, _ = np.histogram(px[:, 0], bins=L_BINS)
    ab /= ab.sum() or 1
    lh = lh / (lh.sum() or 1)
    return np.concatenate([ab, 0.5 * lh])  # lightness counts for less than hue


def _ciede_matrix(colors: np.ndarray, kL: float) -> np.ndarray:
    n = len(colors)
    a = np.repeat(colors, n, axis=0)
    b = np.tile(colors, (n, 1))
    return deltaE_ciede2000(a, b, kL=kL).reshape(n, n)


def _hist_matrix(hists: np.ndarray) -> np.ndarray:
    """Hellinger distance (0 = identical distributions, 1 = no overlap), scaled to 0-100."""
    s = np.sqrt(hists / hists.sum(axis=1, keepdims=True))
    bc = np.clip(s @ s.T, 0, 1)
    return 100 * np.sqrt(1 - bc)


METHODS = ("ciede", "ciede-lowL", "histogram")


def pairwise_distance(pixels: list[np.ndarray], method: str = "histogram") -> np.ndarray:
    """NxN distance between holds. Lower = more similar color."""
    if method == "ciede":
        return _ciede_matrix(np.array([median_color(p) for p in pixels]), kL=1.0)
    if method == "ciede-lowL":  # lightness differences count 1/3 as much (shadows, chalk)
        return _ciede_matrix(np.array([median_color(p) for p in pixels]), kL=3.0)
    if method == "histogram":
        return _hist_matrix(np.array([color_histogram(p) for p in pixels]))
    raise ValueError(method)


def find_route(dist: np.ndarray, seed: int, threshold: float,
               centers: np.ndarray | None = None, max_link: float | None = None) -> list[int]:
    """Indices of holds believed to be on the tapped hold's route (seed included).

    Color only: every hold within `threshold` color distance of the seed.
    With `centers` (N, 2) and `max_link` (pixels): grow outward from the seed,
    adding a color-matching hold only if it is within `max_link` of a hold
    already accepted. This separates two same-colored routes set in different
    parts of the wall, which is common in gyms that reuse colors.
    """
    same_color = dist[seed] <= threshold
    if centers is None or max_link is None:
        return [int(i) for i in np.flatnonzero(same_color)]
    accepted, frontier = {seed}, [seed]
    while frontier:
        i = frontier.pop()
        near = np.hypot(*(centers - centers[i]).T) <= max_link
        for j in np.flatnonzero(same_color & near):
            if int(j) not in accepted:
                accepted.add(int(j))
                frontier.append(int(j))
    return sorted(accepted)
