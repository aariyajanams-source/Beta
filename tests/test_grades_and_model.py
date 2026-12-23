import numpy as np
import pytest

from beta import grade_model as gm
from beta.grades import format_grade, parse_grade, points
from beta.vision.features import FEATURE_NAMES, RouteFeatures


@pytest.mark.parametrize("raw, expected", [("V4", 4), ("v10", 10), (" V0 ", 0), (7, 7), ("12", 12), ("V17", 17)])
def test_parse_grade(raw, expected):
    assert parse_grade(raw) == expected


@pytest.mark.parametrize("raw", ["V18", "V-1", -1, 18, "6a", "Vx", "", "V", True, "4.5"])
def test_parse_grade_rejects(raw):
    with pytest.raises(ValueError):
        parse_grade(raw)


def test_points_and_format():
    assert format_grade(3) == "V3"
    assert points(0, 3) == 100 and points(4, 2) == 500
    assert points(4, 1) == 600  # a flash earns 20% more


def feats(**kw):
    base = dict(
        n_holds=8,
        max_step_m=1.0,
        mean_step_m=0.7,
        height_span_m=3.5,
        lateral_spread_m=0.3,
        mean_hold_size_m=0.1,
        min_hold_size_m=0.07,
        wall_height_m=4.5,
    )
    base.update(kw)
    return RouteFeatures(**base)


def test_prior_is_monotone_in_reach_and_always_unvalidated_and_wide():
    e = gm.PriorEstimator()
    short, long_ = e.estimate(feats(max_step_m=0.7)), e.estimate(feats(max_step_m=1.6))
    assert long_.grade > short.grade
    for r in (short, long_):
        assert not r.validated and r.high - r.low >= 4 and "hand-set" in r.basis
    assert 0 <= e.estimate(feats(max_step_m=9, mean_hold_size_m=0.01, lateral_spread_m=5, n_holds=40)).grade <= 12


def synthetic_training_set(n, noise, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform([4, 0.6, 0.4, 2, 0.1, 0.05, 0.03], [14, 1.8, 1.2, 5, 0.6, 0.15, 0.1], (n, len(FEATURE_NAMES)))
    y = 2 + 3 * X[:, 1] + 8 * (0.14 - X[:, 5]) + rng.normal(0, noise, n)
    return X.tolist(), np.clip(np.round(y), 0, 17).tolist()


def test_training_pipeline_recovers_a_known_relationship_and_beats_the_baseline():
    # A PIPELINE test: labels are generated from a known function, so this checks the fitting and the
    # leave-one-out bookkeeping. It says nothing about how well geometry predicts real climbing grades.
    X, y = synthetic_training_set(80, noise=0.3)
    m = gm.train(X, y)
    assert m.loo_mae < 0.7 and m.loo_mae < m.baseline_mae and m.beats_baseline
    est = m.estimate(feats(max_step_m=1.7, mean_hold_size_m=0.06))
    assert est.validated and est.grade > m.estimate(feats(max_step_m=0.7, mean_hold_size_m=0.13)).grade
    assert est.high - est.low >= 2 and "leave-one-out" in est.basis and "noisy" not in est.note  # 80 routes is not "small"
    small = gm.train(*synthetic_training_set(35, 0.3)).estimate(feats())
    assert "noisy" in small.note


def test_a_model_trained_on_noise_is_flagged_as_not_beating_the_baseline():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (40, len(FEATURE_NAMES))).tolist()
    y = rng.integers(0, 8, 40).astype(float).tolist()
    m = gm.train(X, y)
    assert not m.beats_baseline
    est = m.estimate(feats())
    assert not est.validated and "does NOT beat" in est.note


def test_training_refuses_unusable_data():
    X, y = synthetic_training_set(10, 0.3)
    with pytest.raises(ValueError, match="at least 30"):
        gm.train(X, y)
    X, y = synthetic_training_set(30, 0.3)
    with pytest.raises(ValueError, match="distinct grades"):
        gm.train(X, [3.0] * 15 + [4.0] * 15)
    with pytest.raises(ValueError, match="features per route"):
        gm.train([r[:3] for r in X], y)


def test_constant_feature_does_not_break_training():
    X, y = synthetic_training_set(30, 0.3)
    for row in X:
        row[0] = 8.0
    assert np.isfinite(gm.train(X, y).loo_mae)


def test_model_round_trips_and_rejects_a_different_feature_set(tmp_path):
    X, y = synthetic_training_set(40, 0.3)
    m = gm.train(X, y)
    m.save(tmp_path / "m.json")
    m2 = gm.LinearEstimator.load(tmp_path / "m.json")
    assert m2.estimate(feats()).grade == m.estimate(feats()).grade and m2.n == 40
    bad = tmp_path / "bad.json"
    bad.write_text((tmp_path / "m.json").read_text().replace('"n_holds"', '"holds"'))
    with pytest.raises(ValueError, match="different feature set"):
        gm.LinearEstimator.load(bad)


def test_training_csv_loading(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(",".join([*FEATURE_NAMES, "grade"]) + "\n" + ",".join(["1"] * len(FEATURE_NAMES)) + ",V3\n")
    X, y = gm.load_training_csv(p)
    assert y == [3.0] and len(X[0]) == len(FEATURE_NAMES)
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing column"):
        gm.load_training_csv(p)
    p.write_text(",".join([*FEATURE_NAMES, "grade"]) + "\n" + ",".join(["1"] * len(FEATURE_NAMES)) + ",6a\n")
    with pytest.raises(ValueError, match="row 2"):
        gm.load_training_csv(p)
