"""Find holds of one colour in a wall photo with classical computer vision (no learned model).

Pipeline: downscale -> HSV hue window -> morphological clean-up -> connected components -> shape filters ->
optional watershed split of merged blobs. Everything is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .colours import ColourSpec


@dataclass(frozen=True)
class Hold:
    cx: float  # pixels, in the ORIGINAL image's coordinates, y grows downward
    cy: float
    area: float  # pixels^2 in original coordinates
    bbox: tuple[int, int, int, int]  # x, y, w, h in original coordinates
    solidity: float  # blob area / convex hull area, 1.0 for a perfectly convex blob


@dataclass
class Detection:
    holds: list[Hold]
    width: int
    height: int
    scale: float  # processing scale relative to the original (1.0 = no downscale)
    mask: np.ndarray  # uint8 mask at processing scale, for debugging


def normalise_white(bgr: np.ndarray) -> np.ndarray:
    """Gray-world white balance estimated from the wall itself.

    Indoor lighting tints the whole photo, which shifts every hue and can push holds out of their colour window. The wall
    is usually the largest, most neutral thing in the picture, so we take the less-saturated half of the bright, fairly
    desaturated pixels and scale the channels to make them grey. Skipped when too little of the image qualifies (for
    example a strongly painted wall); the gains are capped so a wrong estimate cannot do much damage.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    candidate = (v > 90) & (s < 110)
    if candidate.mean() < 0.2:
        return bgr
    neutral = candidate & (s <= np.percentile(s[candidate], 50))
    means = np.array([bgr[..., c][neutral].mean() for c in range(3)], dtype=np.float32)
    gains = np.clip(means.mean() / np.maximum(means, 1.0), 0.7, 1.45)
    return np.clip(bgr.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)


def hue_mask(bgr: np.ndarray, spec: ColourSpec) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.int16) * 2  # OpenCV stores hue as 0..179
    d = np.abs((hue - int(round(spec.hue_deg)) + 180) % 360 - 180)  # circular distance, so red wraps correctly
    m = (d <= spec.tol_deg) & (hsv[..., 1] >= spec.s_min) & (hsv[..., 2] >= spec.v_min)
    return m.astype(np.uint8) * 255


def _split_merged(mask: np.ndarray, labels: np.ndarray, stats: np.ndarray) -> np.ndarray:
    """Split blobs that look like several touching holds, using the distance transform and a watershed."""
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) < 3:
        return mask
    median = float(np.median(areas))
    out = mask.copy()
    for i in range(1, stats.shape[0]):
        x, y, w, h, area = stats[i]
        if area < 1.3 * median:
            continue
        pad = 3
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        hull = cv2.convexHull(max(cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea))
        if area / max(cv2.contourArea(hull), 1.0) > 0.93:  # nearly convex: one hold, however large
            continue
        peaks = (dist > 0.6 * dist.max()).astype(np.uint8)
        n, markers = cv2.connectedComponents(peaks)  # 0 = not part of a core, 1..n-1 = the cores
        if n <= 2:  # a single core: nothing to split
            continue
        ws_in = cv2.cvtColor(comp * 255, cv2.COLOR_GRAY2BGR)
        markers = markers.astype(np.int32)
        markers[comp == 0] = n  # everything outside the blob is one more seed, so lines only form inside it
        cv2.watershed(ws_in, markers)
        line = (markers == -1) & (comp > 0)
        sub = out[y0:y1, x0:x1]
        sub[line] = 0  # cut the blob along the watershed lines
    return out


def detect_holds(
    bgr: np.ndarray,
    spec: ColourSpec,
    *,
    max_side: int = 1280,
    min_area_frac: float = 0.00012,
    max_area_frac: float = 0.02,
    min_solidity: float = 0.55,
    split_touching: bool = True,
    white_balance: bool = True,
) -> Detection:
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("expected a 3-channel BGR image")
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, max_side / max(h0, w0))
    img = cv2.resize(bgr, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    h, w = img.shape[:2]

    if white_balance:
        img = normalise_white(img)
    mask = hue_mask(cv2.GaussianBlur(img, (5, 5), 0), spec)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)

    if split_touching:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        mask = _split_merged(mask, labels, stats)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    total = float(h * w)
    holds: list[Hold] = []
    inv = 1.0 / scale
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / total
        if frac < min_area_frac or frac > max_area_frac:
            continue
        comp = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0
        if solidity < min_solidity:
            continue
        cx, cy = centroids[i]
        holds.append(
            Hold(
                cx=float(cx * inv),
                cy=float(cy * inv),
                area=float(area * inv * inv),
                bbox=(round(x * inv), round(y * inv), round(bw * inv), round(bh * inv)),
                solidity=float(solidity),
            )
        )
    holds.sort(key=lambda hd: -hd.cy)  # bottom of the wall first
    return Detection(holds, w0, h0, scale, mask)


def suggest_colours(bgr: np.ndarray, min_holds: int = 2) -> list[tuple[str, int]]:
    """Which named colours appear to form routes in this photo: (name, number of blobs), most blobs first."""
    from .colours import NAMED_HUES, parse_colour

    found = []
    for name in NAMED_HUES:
        n = len(detect_holds(bgr, parse_colour(name)).holds)
        if n >= min_holds:
            found.append((name, n))
    return sorted(found, key=lambda t: -t[1])


def draw_overlay(bgr: np.ndarray, det: Detection) -> np.ndarray:
    """Return a copy of the image with a ring and a numbered badge on each detected hold (1 = lowest)."""
    out = bgr.copy()
    unit = max(out.shape[:2]) / 700
    thick = max(2, round(unit * 2))
    font, fscale = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, unit * 0.55)
    for i, hd in enumerate(det.holds, start=1):
        c = (round(hd.cx), round(hd.cy))
        r = max(8, round((hd.area / np.pi) ** 0.5 * 1.3))
        cv2.circle(out, c, r, (255, 255, 255), thick + 2, cv2.LINE_AA)
        cv2.circle(out, c, r, (0, 0, 0), thick, cv2.LINE_AA)
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
        bx, by = c[0] - r - tw // 2, c[1] - r - th  # badge centre, up and to the left of the ring
        cv2.circle(out, (bx, by), max(tw, th) // 2 + 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(out, label, (bx - tw // 2, by + th // 2), font, fscale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
