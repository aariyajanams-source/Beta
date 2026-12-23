"""Synthetic climbing-wall photos with known hold positions, for testing and benchmarking the detector.

These are drawn images, not photographs. They are designed to be awkward in the ways real walls are (lighting
gradients, noise, JPEG artefacts, same-hue neighbours, touching holds, dark volumes), but they are NOT a substitute
for real photos, and a score on them says little about performance on real gym photos.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

from .colours import NAMED_HUES

TIERS = ("easy", "medium", "hard")
W, H = 1000, 1400
HOLD_SIZE = 20  # base radius in pixels


@dataclass
class TruthHold:
    cx: float
    cy: float
    radius: float


@dataclass
class SynthImage:
    bgr: np.ndarray
    colour: str  # target colour name
    truth: list[TruthHold]  # target holds (empty if the colour is absent)
    tier: str


def _bgr(hue_deg: float, rng: np.random.Generator, tier: str = "easy") -> tuple[int, int, int]:
    jitter = {"easy": 4.0, "medium": 6.0, "hard": 9.0}[tier]
    s_lo = {"easy": 0.65, "medium": 0.55, "hard": 0.40}[tier]  # faded or chalky holds are less saturated
    h = ((hue_deg + rng.uniform(-jitter, jitter)) % 360) / 360
    s = rng.uniform(s_lo, 0.95)
    v = rng.uniform(0.70, 0.95)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(b * 255), int(g * 255), int(r * 255)


def _draw_hold(
    img: np.ndarray, cx: float, cy: float, radius: float, colour: tuple[int, int, int], rng: np.random.Generator
) -> None:
    a, b = radius * rng.uniform(0.9, 1.3), radius * rng.uniform(0.65, 1.0)
    ang = rng.uniform(0, 180)
    c = (round(cx), round(cy))
    cv2.ellipse(img, c, (round(a), round(b)), ang, 0, 360, colour, -1, cv2.LINE_AA)
    dark = tuple(int(v * 0.72) for v in colour)
    cv2.ellipse(img, c, (round(a), round(b)), ang, 20, 160, dark, max(2, round(radius * 0.18)), cv2.LINE_AA)  # shaded lower edge
    light = tuple(min(255, int(v * 1.15) + 12) for v in colour)
    cv2.ellipse(
        img,
        (c[0] - round(a * 0.2), c[1] - round(b * 0.25)),
        (round(a * 0.4), round(b * 0.3)),
        ang,
        0,
        360,
        light,
        -1,
        cv2.LINE_AA,
    )


def _place_route(
    rng: np.random.Generator, n: int, taken: list[tuple[float, float]], min_gap: float, x_mid: float, amp: float
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    ys = np.linspace(0.88 * H, 0.12 * H, n)
    phase = rng.uniform(0, 6.28)
    for i, y in enumerate(ys):
        for _ in range(60):
            x = x_mid + amp * np.sin(phase + i * 0.9) + rng.normal(0, 40)
            yy = y + rng.normal(0, 22)
            if (
                40 < x < W - 40
                and 40 < yy < H - 40
                and all((x - px) ** 2 + (yy - py) ** 2 >= min_gap**2 for px, py in taken + pts)
            ):
                pts.append((x, yy))
                break
    return pts


def make_image(seed: int, tier: str = "medium", colour: str | None = None, absent: bool = False) -> SynthImage:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    rng = np.random.default_rng(seed)
    names = list(NAMED_HUES)
    colour = colour or names[int(rng.integers(len(names)))]

    base = np.array(rng.choice([215, 225, 232]), dtype=np.float32) + rng.normal(0, 2, 3)
    img = np.clip(np.tile(base, (H, W, 1)) + rng.normal(0, 5, (H, W, 1)), 0, 255).astype(np.uint8)
    for x in (int(W * rng.uniform(0.3, 0.4)), int(W * rng.uniform(0.6, 0.7))):  # panel seams
        cv2.line(img, (x, 0), (x, H), (150, 150, 150), 2)
    for y in (int(H * rng.uniform(0.3, 0.4)), int(H * rng.uniform(0.62, 0.72))):
        cv2.line(img, (0, y), (W, y), (150, 150, 150), 2)
    for y in range(40, H, 80):  # bolt-hole grid: small dark dots the detector must ignore
        for x in range(40, W, 80):
            cv2.circle(img, (x, y), 3, (90, 90, 90), -1, cv2.LINE_AA)
    if tier != "easy":  # grey volumes (low saturation, so they must not be detected)
        for _ in range(int(rng.integers(1, 3))):
            pts = np.array([[rng.uniform(0, W), rng.uniform(0, H)] for _ in range(5)], dtype=np.int32)
            cv2.fillPoly(img, [cv2.convexHull(pts)], (int(rng.uniform(70, 140)),) * 3, cv2.LINE_AA)

    gap = {"easy": 3.2, "medium": 2.6, "hard": 1.15}[tier] * HOLD_SIZE
    taken: list[tuple[float, float]] = []
    truth: list[TruthHold] = []

    other = [c for c in names if c != colour]
    near = {"red": "orange", "orange": "red", "pink": "red", "purple": "pink", "yellow": "orange"}.get(colour)
    distractors = [near] if (tier != "easy" and near and rng.random() < 0.8) else []
    distractors += [c for c in rng.permutation(other)[: 2 if tier == "easy" else 3] if c not in distractors]
    routes: list[tuple[str, list[tuple[float, float]], bool]] = []
    if not absent:
        k = int(rng.integers(6, 13))
        pts = _place_route(rng, k, taken, 3.0 * HOLD_SIZE, rng.uniform(0.35, 0.65) * W, rng.uniform(0.1, 0.25) * W)
        if tier == "hard" and len(pts) >= 4:  # force one touching pair
            x, y = pts[2]
            pts.append((x + 1.5 * HOLD_SIZE, y + 0.3 * HOLD_SIZE))
        taken += pts
        routes.append((colour, pts, True))
    for name in distractors:
        pts = _place_route(rng, int(rng.integers(5, 10)), taken, gap, rng.uniform(0.2, 0.8) * W, rng.uniform(0.05, 0.3) * W)
        taken += pts
        routes.append((name, pts, False))

    for name, pts, is_target in routes:
        for x, y in pts:
            r = HOLD_SIZE * rng.uniform(0.8, 1.35)
            _draw_hold(img, x, y, r, _bgr(NAMED_HUES[name], rng, tier), rng)
            if is_target:
                truth.append(TruthHold(x, y, r))

    f = img.astype(np.float32)
    if tier in ("medium", "hard"):
        lo, hi = (0.8, 1.1) if tier == "medium" else (0.55, 1.2)
        f *= np.linspace(hi, lo, H, dtype=np.float32)[:, None, None]
        if tier == "hard":
            f *= np.linspace(lo, hi, W, dtype=np.float32)[None, :, None]
            shadow = np.zeros((H, W), np.float32)
            cv2.ellipse(
                shadow, (int(rng.uniform(0.2, 0.8) * W), int(rng.uniform(0.2, 0.8) * H)), (260, 380), 20, 0, 360, 0.35, -1
            )
            f *= (1.0 - cv2.GaussianBlur(shadow, (0, 0), 60))[:, :, None]
    if tier != "easy":  # white-balance cast from indoor lighting: per-channel gains shift every hue a little
        spread = 0.08 if tier == "medium" else 0.16
        f *= rng.uniform(1 - spread, 1 + spread, 3).astype(np.float32)[None, None, :]
    sigma = {"easy": 2.0, "medium": 5.0, "hard": 10.0}[tier]
    f += rng.normal(0, sigma, f.shape).astype(np.float32)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if tier == "hard":
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
    if tier != "easy":  # JPEG round trip
        q = 70 if tier == "medium" else 40
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        assert ok
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return SynthImage(img, colour, truth, tier)
