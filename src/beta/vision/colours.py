"""Route colours. Holds on a route are usually one colour; we select them by hue in HSV space.

Chromatic colours only. White, black and grey holds cannot be told apart from the wall by hue and are not supported.
"""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass

# Hue centres in degrees, and how far either side of the centre still counts as that colour. Windows are narrow where
# neighbours are close (orange and red are only 22 degrees apart) and wide where they are far (blue).
NAMED_HUES: dict[str, float] = {
    "red": 0.0,
    "orange": 22.0,
    "yellow": 52.0,
    "green": 120.0,
    "blue": 225.0,
    "purple": 275.0,
    "pink": 330.0,
}
NAMED_TOL_DEG: dict[str, float] = {
    "red": 12.0,
    "orange": 11.0,
    "yellow": 14.0,
    "green": 25.0,
    "blue": 28.0,
    "purple": 20.0,
    "pink": 14.0,
}
DEFAULT_TOL_DEG = 14.0  # for hex samples, which are matched against the actual colour of your holds
DEFAULT_S_MIN = 90  # 0..255
DEFAULT_V_MIN = 70  # 0..255


class UnsupportedColour(ValueError):
    pass


@dataclass(frozen=True)
class ColourSpec:
    name: str
    hue_deg: float
    tol_deg: float = DEFAULT_TOL_DEG
    s_min: int = DEFAULT_S_MIN
    v_min: int = DEFAULT_V_MIN


def parse_colour(text: str, tol_deg: float | None = None) -> ColourSpec:
    """A colour name (red, orange, yellow, green, blue, purple, pink) or a hex sample like #d02030.

    tol_deg overrides the hue window (degrees either side of the centre); by default each colour has its own."""
    t = text.strip().lower()
    if t in NAMED_HUES:
        return ColourSpec(t, NAMED_HUES[t], tol_deg if tol_deg is not None else NAMED_TOL_DEG[t])
    if re.fullmatch(r"#[0-9a-f]{6}", t):
        r, g, b = (int(t[i : i + 2], 16) / 255 for i in (1, 3, 5))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s < 0.30 or v < 0.20:
            raise UnsupportedColour(
                f"{text} is too grey, white or dark: holds like this cannot be separated from the wall by hue. "
                "Pick a chromatic colour."
            )
        return ColourSpec(t, h * 360.0, tol_deg if tol_deg is not None else DEFAULT_TOL_DEG)
    raise UnsupportedColour(f"unknown colour {text!r}; use one of {', '.join(NAMED_HUES)} or a hex sample such as #d02030")
