"""Geometric features of a detected route, in metres (given the visible wall height), for grade models."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .holds import Detection

FEATURE_NAMES = [
    "n_holds",
    "max_step_m",
    "mean_step_m",
    "height_span_m",
    "lateral_spread_m",
    "mean_hold_size_m",
    "min_hold_size_m",
]
MIN_HOLDS = 3
DEFAULT_WALL_HEIGHT_M = 4.5  # an assumption, not a measurement; pass the real visible height whenever it is known


@dataclass(frozen=True)
class RouteFeatures:
    n_holds: int
    max_step_m: float  # longest straight-line gap between consecutive holds, bottom to top
    mean_step_m: float
    height_span_m: float  # vertical distance from lowest to highest hold
    lateral_spread_m: float  # standard deviation of hold x positions
    mean_hold_size_m: float  # side of the square with the same area as the hold, averaged
    min_hold_size_m: float
    wall_height_m: float  # the scale assumption used to convert pixels to metres

    def vector(self) -> list[float]:
        d = asdict(self)
        return [float(d[k]) for k in FEATURE_NAMES]

    def as_dict(self) -> dict[str, float]:
        return {k: (int(v) if k == "n_holds" else round(float(v), 4)) for k, v in asdict(self).items()}


def route_features(det: Detection, wall_height_m: float = DEFAULT_WALL_HEIGHT_M) -> RouteFeatures | None:
    """None when fewer than MIN_HOLDS holds were found: a handful of holds says nothing about a route."""
    if wall_height_m <= 0:
        raise ValueError("wall_height_m must be positive")
    if len(det.holds) < MIN_HOLDS:
        return None
    m_per_px = wall_height_m / det.height
    xy = np.array([(h.cx, h.cy) for h in det.holds]) * m_per_px  # already bottom-first
    steps = np.hypot(*np.diff(xy, axis=0).T)
    sizes = np.sqrt([h.area for h in det.holds]) * m_per_px
    return RouteFeatures(
        n_holds=len(det.holds),
        max_step_m=float(steps.max()),
        mean_step_m=float(steps.mean()),
        height_span_m=float(xy[:, 1].max() - xy[:, 1].min()),
        lateral_spread_m=float(xy[:, 0].std()),
        mean_hold_size_m=float(sizes.mean()),
        min_hold_size_m=float(sizes.min()),
        wall_height_m=wall_height_m,
    )
