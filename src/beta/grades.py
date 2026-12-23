"""V-scale grades. Fontainebleau grades are not supported: the V/Font correspondence is approximate and gym-specific."""

from __future__ import annotations

import re

MIN_V, MAX_V = 0, 17
_RE = re.compile(r"^\s*[vV]\s*(\d{1,2})\s*$")


def parse_grade(value: str | int) -> int:
    if isinstance(value, bool):
        raise ValueError("grade must be a V grade like 'V4' or the number 4")
    if isinstance(value, int):
        g = value
    else:
        text = str(value).strip()
        m = _RE.match(text)
        if m:
            g = int(m.group(1))
        elif text.isdigit():
            g = int(text)
        else:
            raise ValueError(f"unrecognised grade {value!r}; use the V scale, e.g. 'V4'")
    if not MIN_V <= g <= MAX_V:
        raise ValueError(f"grade must be between V{MIN_V} and V{MAX_V}")
    return g


def format_grade(g: int) -> str:
    return f"V{g}"


def points(grade: int, attempts: int) -> int:
    """Leaderboard points for sending a problem: 100 per grade step (V0 = 100), +20% for a flash (sent first try)."""
    base = (grade + 1) * 100
    return round(base * 1.2) if attempts == 1 else base
