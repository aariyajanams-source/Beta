"""Grade estimation from route geometry. Two estimators behind one interface.

* PriorEstimator: hand-set weights. A placeholder that returns a deliberately wide band and says it is unvalidated.
* LinearEstimator: ridge regression you fit yourself on routes whose grades you know (e.g. problems your gym has set
  and graded). It reports its own leave-one-out error, and refuses to train on too little data.

Neither has been evaluated against real climbing grades. Geometry alone is a weak signal for grade: it ignores hold
type, wall angle, movement style and setter intent.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .grades import MAX_V, format_grade, parse_grade
from .vision.features import FEATURE_NAMES, RouteFeatures

MIN_TRAIN_ROUTES = 30
SMALL_SAMPLE = 60  # below this the cross-validated error is itself a noisy number


@dataclass(frozen=True)
class Estimate:
    grade: int  # V grade, as an integer
    low: int
    high: int
    basis: str
    validated: bool  # True only for a model with a measured error on labelled data you supplied
    note: str

    def as_dict(self) -> dict:
        return {
            "grade": format_grade(self.grade),
            "low": format_grade(self.low),
            "high": format_grade(self.high),
            "basis": self.basis,
            "validated": self.validated,
            "note": self.note,
        }


class Estimator(Protocol):
    def estimate(self, f: RouteFeatures) -> Estimate: ...


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


class PriorEstimator:
    """Longer reaches, smaller holds, more sideways travel and more moves read as harder. Weights are hand-set."""

    def estimate(self, f: RouteFeatures) -> Estimate:
        score = (
            1.0
            + 5.0 * _clip01((f.max_step_m - 0.7) / 0.9)
            + 3.0 * _clip01((0.14 - f.mean_hold_size_m) / 0.10)
            + 2.0 * _clip01(f.lateral_spread_m / 0.6)
            + 1.0 * _clip01((f.n_holds - 6) / 10)
        )
        g = max(0, min(12, round(score)))
        return Estimate(
            g,
            max(0, g - 3),
            min(MAX_V, g + 3),
            "prior: hand-set weights, not fitted to data",
            False,
            "Treat as a rough starting point only; train a LinearEstimator on routes graded in your gym.",
        )


class LinearEstimator:
    def __init__(
        self,
        mean: list[float],
        std: list[float],
        coef: list[float],
        intercept: float,
        n: int,
        loo_mae: float,
        baseline_mae: float,
    ):
        self.mean, self.std, self.coef, self.intercept = mean, std, coef, intercept
        self.n, self.loo_mae, self.baseline_mae = n, loo_mae, baseline_mae

    @property
    def beats_baseline(self) -> bool:
        """Does the model predict held-out routes better than always answering with the average grade?"""
        return self.loo_mae < self.baseline_mae

    def _predict_raw(self, x: list[float]) -> float:
        z = (np.array(x) - np.array(self.mean)) / np.array(self.std)
        return float(z @ np.array(self.coef) + self.intercept)

    def estimate(self, f: RouteFeatures) -> Estimate:
        raw = self._predict_raw(f.vector())
        g = max(0, min(MAX_V, round(raw)))
        half = max(1, math.ceil(self.loo_mae))
        return Estimate(
            g,
            max(0, g - half),
            min(MAX_V, g + half),
            f"linear model trained on {self.n} routes; leave-one-out MAE {self.loo_mae:.2f} grades "
            f"(always answering the average grade: {self.baseline_mae:.2f})",
            self.beats_baseline,
            "The band is the model's own cross-validated average error, not a guarantee for any single route."
            + ("" if self.beats_baseline else " This model does NOT beat answering the average grade; do not trust it.")
            + (
                f" Only {self.n} routes: the error estimate is noisy and beating the baseline can happen by chance."
                if self.n < SMALL_SAMPLE
                else ""
            ),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "features": FEATURE_NAMES,
                    "mean": self.mean,
                    "std": self.std,
                    "coef": self.coef,
                    "intercept": self.intercept,
                    "n": self.n,
                    "loo_mae": self.loo_mae,
                    "baseline_mae": self.baseline_mae,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearEstimator:
        d = json.loads(Path(path).read_text())
        if d.get("features") != FEATURE_NAMES:
            raise ValueError("model was trained with a different feature set; retrain it")
        return cls(d["mean"], d["std"], d["coef"], d["intercept"], d["n"], d["loo_mae"], d["baseline_mae"])


def _fit(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Ridge regression with an unpenalised intercept. Returns (coefficients, intercept)."""
    xm, ym = X.mean(axis=0), float(y.mean())
    Xc = X - xm
    coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return coef, ym - float(xm @ coef)


def train(X: list[list[float]], y: list[float], lam: float = 1.0) -> LinearEstimator:
    Xa, ya = np.array(X, dtype=float), np.array(y, dtype=float)
    n = len(ya)
    if n < MIN_TRAIN_ROUTES:
        raise ValueError(f"need at least {MIN_TRAIN_ROUTES} labelled routes to train, got {n}")
    if Xa.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features per route")
    if len(set(ya.tolist())) < 3:
        raise ValueError("labels cover fewer than 3 distinct grades; a model needs a range to learn from")
    mean, std = Xa.mean(axis=0), Xa.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)  # a constant feature carries no information; avoid dividing by zero
    Z = (Xa - mean) / std
    errs, base_errs = [], []
    for i in range(n):  # leave-one-out: refit without route i, then predict route i
        keep = np.arange(n) != i
        coef, b = _fit(Z[keep], ya[keep], lam)
        errs.append(abs(float(Z[i] @ coef + b) - ya[i]))
        base_errs.append(abs(float(ya[keep].mean()) - ya[i]))
    coef, b = _fit(Z, ya, lam)
    return LinearEstimator(mean.tolist(), std.tolist(), coef.tolist(), b, n, float(np.mean(errs)), float(np.mean(base_errs)))


def load_training_csv(path: str | Path) -> tuple[list[list[float]], list[float]]:
    X, y = [], []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in [*FEATURE_NAMES, "grade"] if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(missing)}")
        for i, row in enumerate(rd, start=2):
            try:
                X.append([float(row[k]) for k in FEATURE_NAMES])
                y.append(float(parse_grade(row["grade"])))
            except (ValueError, TypeError) as e:
                raise ValueError(f"row {i}: {e}") from e
    return X, y
