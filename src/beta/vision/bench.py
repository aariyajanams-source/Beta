"""Detection benchmark on synthetic walls: precision, recall, F1 and localisation error per tier."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .colours import parse_colour
from .holds import detect_holds
from .synth import TIERS, SynthImage, make_image


def match(pred: list[tuple[float, float]], truth: list[tuple[float, float, float]]) -> tuple[int, list[float]]:
    """Greedy one-to-one matching by distance. A prediction counts if it is within 0.8 x the true hold radius (min 8 px)."""
    pairs = sorted(
        (
            (np.hypot(px - tx, py - ty), pi, ti)
            for pi, (px, py) in enumerate(pred)
            for ti, (tx, ty, tr) in enumerate(truth)
            if np.hypot(px - tx, py - ty) <= max(8.0, 0.8 * tr)
        ),
    )
    used_p, used_t, errs = set(), set(), []
    for d, pi, ti in pairs:
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        errs.append(float(d))
    return len(used_p), errs


@dataclass
class TierResult:
    tier: str
    images: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    errs: list[float] = field(default_factory=list)
    absent_images: int = 0
    absent_with_false_positives: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_err(self) -> float:
        return float(np.mean(self.errs)) if self.errs else float("nan")


def evaluate(sample: SynthImage, **detect_kw) -> tuple[int, int, int, list[float]]:
    det = detect_holds(sample.bgr, parse_colour(sample.colour), **detect_kw)
    pred = [(h.cx, h.cy) for h in det.holds]
    tp, errs = match(pred, [(t.cx, t.cy, t.radius) for t in sample.truth])
    return tp, len(pred) - tp, len(sample.truth) - tp, errs


def run_benchmark(n_per_tier: int = 30, seed: int = 0, absent_every: int = 10, **detect_kw) -> list[TierResult]:
    results = []
    for ti, tier in enumerate(TIERS):
        res = TierResult(tier)
        for i in range(n_per_tier):
            absent = absent_every > 0 and i % absent_every == absent_every - 1
            sample = make_image(seed * 100003 + ti * 1009 + i, tier, absent=absent)
            tp, fp, fn, errs = evaluate(sample, **detect_kw)
            res.images += 1
            if absent:
                res.absent_images += 1
                res.absent_with_false_positives += fp > 0
            res.tp, res.fp, res.fn = res.tp + tp, res.fp + fp, res.fn + fn
            res.errs += errs
        results.append(res)
    return results
