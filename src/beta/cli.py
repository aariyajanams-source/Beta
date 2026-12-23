"""Command line: run the server, try the detector on a photo, benchmark it, build and train a grade model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from . import grade_model
from .grades import parse_grade
from .imageio import ImageRejected, decode
from .vision.bench import run_benchmark
from .vision.colours import UnsupportedColour, parse_colour
from .vision.features import DEFAULT_WALL_HEIGHT_M, FEATURE_NAMES, route_features
from .vision.holds import detect_holds, draw_overlay, suggest_colours
from .vision.synth import TIERS, make_image


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="beta", description="Bouldering tracker and wall-photo route finder.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the web app and API")
    s.add_argument("--db", default="beta.db")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--model", help="a model.json from `beta train`; without it the unvalidated prior is used")

    s = sub.add_parser("detect", help="find the holds of one colour in a photo")
    s.add_argument("image")
    s.add_argument("--colour", required=True)
    s.add_argument("--overlay", help="write a copy of the photo with the detected holds numbered")
    s.add_argument(
        "--wall-height", type=float, default=DEFAULT_WALL_HEIGHT_M, help="visible wall height in metres (default: an assumption)"
    )
    s.add_argument("--hue-tol", type=float, default=None, help="override the hue window, in degrees either side")
    s.add_argument("--no-white-balance", action="store_true")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("colours", help="list the colours that look like routes in a photo")
    s.add_argument("image")

    s = sub.add_parser("features", help="print one CSV row of route features, to build a training file")
    s.add_argument("image")
    s.add_argument("--colour", required=True)
    s.add_argument("--grade", help="the known grade of this route, e.g. V4")
    s.add_argument("--wall-height", type=float, default=DEFAULT_WALL_HEIGHT_M)
    s.add_argument("--header", action="store_true")

    s = sub.add_parser("train", help="fit a grade model on a CSV of routes with known grades")
    s.add_argument("csv")
    s.add_argument("--out", required=True)
    s.add_argument("--lam", type=float, default=1.0, help="ridge strength")

    s = sub.add_parser("bench", help="measure the detector on synthetic walls")
    s.add_argument("--n", type=int, default=30, help="images per difficulty tier")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--no-white-balance", action="store_true")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("synth", help="write sample synthetic wall images to try the detector on")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--tier", choices=TIERS, default="medium")
    s.add_argument("--seed", type=int, default=0)
    return p


def _load(path: str):
    try:
        return decode(Path(path).read_bytes())
    except ImageRejected as e:
        raise SystemExit(f"error: {e}") from None
    except OSError as e:
        raise SystemExit(f"error: cannot read {path}: {e.strerror}") from None


def run(argv: list[str] | None = None, out: Callable[[str], Any] = print) -> int:
    a = _parser().parse_args(argv)
    try:
        return _run(a, out)
    except (UnsupportedColour, ValueError) as e:
        out(f"error: {e}")
        return 1


def _run(a: argparse.Namespace, out: Callable[[str], Any]) -> int:
    if a.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(a.db, model_path=a.model), host=a.host, port=a.port)
        return 0

    if a.cmd == "detect":
        img = _load(a.image)
        det = detect_holds(img, parse_colour(a.colour, a.hue_tol), white_balance=not a.no_white_balance)
        feats = route_features(det, a.wall_height)
        est = grade_model.PriorEstimator().estimate(feats) if feats else None
        if a.overlay:
            cv2.imwrite(a.overlay, draw_overlay(img, det))
        if a.json:
            out(
                json.dumps(
                    {
                        "holds": [{"x": round(h.cx), "y": round(h.cy), "area": round(h.area)} for h in det.holds],
                        "features": feats.as_dict() if feats else None,
                        "estimate": est.as_dict() if est else None,
                    },
                    indent=2,
                )
            )
            return 0
        out(f"{len(det.holds)} {a.colour} holds found in a {det.width}x{det.height} image (bottom to top):")
        for i, h in enumerate(det.holds, start=1):
            out(f"  {i:>2}  x={h.cx:7.1f}  y={h.cy:7.1f}  area={h.area:7.0f}px  solidity={h.solidity:.2f}")
        if feats:
            out(
                f"features (wall height assumed {a.wall_height} m): "
                + ", ".join(f"{k}={v}" for k, v in feats.as_dict().items() if k != "wall_height_m")
            )
            out(
                f"prior estimate: {est.as_dict()['grade']} (range {est.as_dict()['low']} to {est.as_dict()['high']}), UNVALIDATED"
            )
        else:
            out("fewer than 3 holds found: no features or estimate")
        if a.overlay:
            out(f"overlay written to {a.overlay}")
        return 0

    if a.cmd == "colours":
        found = suggest_colours(_load(a.image))
        out("\n".join(f"{n:<8} {c} blobs" for n, c in found) if found else "no colour forms a group of at least 2 holds")
        return 0

    if a.cmd == "features":
        det = detect_holds(_load(a.image), parse_colour(a.colour))
        feats = route_features(det, a.wall_height)
        if feats is None:
            raise ValueError("fewer than 3 holds found; cannot compute features")
        w = csv.writer(sys.stdout if out is print else _Sink(out))
        if a.header:
            w.writerow([*FEATURE_NAMES, "grade"])
        w.writerow([*(round(v, 4) for v in feats.vector()), parse_grade(a.grade) if a.grade else ""])
        return 0

    if a.cmd == "train":
        X, y = grade_model.load_training_csv(a.csv)
        m = grade_model.train(X, y, a.lam)
        m.save(a.out)
        out(
            f"trained on {m.n} routes; leave-one-out MAE {m.loo_mae:.2f} grades; "
            f"always answering the average grade: {m.baseline_mae:.2f}"
        )
        out(
            "this model beats the average-grade baseline"
            if m.beats_baseline
            else "WARNING: this model does NOT beat the average-grade baseline"
        )
        out(f"saved to {a.out}")
        return 0 if m.beats_baseline else 3

    if a.cmd == "bench":
        res = run_benchmark(a.n, a.seed, white_balance=not a.no_white_balance)
        if a.json:
            out(
                json.dumps(
                    [
                        {
                            "tier": r.tier,
                            "images": r.images,
                            "precision": r.precision,
                            "recall": r.recall,
                            "f1": r.f1,
                            "mean_error_px": r.mean_err,
                            "tp": r.tp,
                            "fp": r.fp,
                            "fn": r.fn,
                            "absent_images": r.absent_images,
                            "absent_with_false_positives": r.absent_with_false_positives,
                        }
                        for r in res
                    ],
                    indent=2,
                )
            )
            return 0
        out("tier    images  precision  recall   F1     mean error  tp/fp/fn        empty-colour images with a false hold")
        for r in res:
            out(
                f"{r.tier:<7} {r.images:<7} {r.precision:<10.3f} {r.recall:<8.3f} {r.f1:<6.3f} {r.mean_err:<5.1f} px    "
                f"{f'{r.tp}/{r.fp}/{r.fn}':<14} {r.absent_with_false_positives} of {r.absent_images}"
            )
        out("synthetic drawn walls, not photographs; see README")
        return 0

    if a.cmd == "synth":
        d = Path(a.out)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            s = make_image(a.seed + i, a.tier)
            cv2.imwrite(str(d / f"wall_{a.tier}_{a.seed + i}_{s.colour}.png"), s.bgr)
            out(f"wrote wall_{a.tier}_{a.seed + i}_{s.colour}.png ({len(s.truth)} {s.colour} holds)")
        return 0
    raise AssertionError(a.cmd)  # pragma: no cover


class _Sink:
    def __init__(self, out: Callable[[str], Any]):
        self.out = out

    def write(self, text: str) -> int:
        if text.strip():
            self.out(text.rstrip("\r\n"))
        return len(text)


def main() -> None:  # pragma: no cover
    sys.exit(run())
