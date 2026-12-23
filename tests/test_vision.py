import cv2
import numpy as np
import pytest

from beta.vision.bench import match, run_benchmark
from beta.vision.colours import UnsupportedColour, parse_colour
from beta.vision.features import MIN_HOLDS, route_features
from beta.vision.holds import Detection, Hold, detect_holds, draw_overlay, hue_mask, normalise_white, suggest_colours
from beta.vision.synth import TIERS, make_image

from .conftest import draw_hold, flat_wall

RED, GREEN, BLUE, YELLOW, GREY = (30, 30, 210), (40, 180, 40), (200, 60, 30), (30, 210, 220), (120, 120, 120)


def wall_with(holds, colour, r=18):
    img = flat_wall()
    for cx, cy in holds:
        draw_hold(img, cx, cy, r, colour)
    return img


# ---- colours -----------------------------------------------------------------------------------------------------


def test_named_and_hex_colours():
    assert parse_colour("Red").hue_deg == 0 and parse_colour(" blue ").hue_deg == 225
    assert parse_colour("blue").tol_deg > parse_colour("orange").tol_deg and parse_colour("red", 20).tol_deg == 20
    spec = parse_colour("#00ff00")
    assert abs(spec.hue_deg - 120) < 1


@pytest.mark.parametrize("bad", ["teal", "#808080", "#ffffff", "#101010", "ff0000", "#12345"])
def test_unsupported_colours_are_rejected_with_a_reason(bad):
    with pytest.raises(UnsupportedColour):
        parse_colour(bad)


def test_red_hue_window_wraps_around_zero():
    hsv = np.zeros((2, 2, 3), np.uint8)
    hsv[..., 1:] = 255
    hsv[0, 0, 0], hsv[0, 1, 0] = 3, 176  # 6 degrees and 352 degrees: both red
    hsv[1, 0, 0], hsv[1, 1, 0] = 25, 90  # 50 degrees (yellow-ish) and 180 degrees (cyan)
    m = hue_mask(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), parse_colour("red"))
    assert m[0, 0] and m[0, 1] and not m[1, 0] and not m[1, 1]


# ---- detection ---------------------------------------------------------------------------------------------------


def test_detects_known_holds_with_accurate_centroids_and_ignores_other_colours():
    targets = [(100, 500), (180, 400), (260, 300), (200, 150)]
    img = wall_with(targets, RED)
    for cx, cy in [(300, 450), (60, 200)]:
        draw_hold(img, cx, cy, 18, GREEN)
    det = detect_holds(img, parse_colour("red"))
    assert [(round(h.cx), round(h.cy)) for h in det.holds] == [(100, 500), (180, 400), (260, 300), (200, 150)]  # bottom first
    assert all(abs(h.area - np.pi * 18**2) / (np.pi * 18**2) < 0.12 for h in det.holds)
    assert len(detect_holds(img, parse_colour("green")).holds) == 2


def test_absent_colour_and_grey_wall_give_no_holds():
    assert detect_holds(flat_wall(), parse_colour("red")).holds == []
    assert detect_holds(wall_with([(100, 100)], GREEN), parse_colour("red")).holds == []


def test_specks_and_huge_blobs_are_rejected():
    img = wall_with([(100, 100)], RED, r=2)  # a speck, well under the minimum area
    cv2.rectangle(img, (150, 150), (390, 590), RED, -1)  # a panel-sized blob, over the maximum area
    assert detect_holds(img, parse_colour("red")).holds == []


def test_coordinates_are_reported_in_original_pixels_when_the_image_is_downscaled():
    img = np.full((2400, 1600, 3), 200, np.uint8)
    draw_hold(img, 800, 1200, 60, RED)
    det = detect_holds(img, parse_colour("red"), max_side=1200)
    assert det.scale == 0.5 and len(det.holds) == 1
    h = det.holds[0]
    assert abs(h.cx - 800) < 3 and abs(h.cy - 1200) < 3 and abs(h.area - np.pi * 60**2) / (np.pi * 60**2) < 0.05
    assert det.width == 1600 and det.height == 2400


def test_a_dumbbell_of_two_holds_is_split_but_one_large_oval_is_not():
    img = flat_wall(800, 1200)
    cv2.circle(img, (200, 300), 30, RED, -1)
    cv2.circle(img, (256, 300), 30, RED, -1)  # two overlapping holds with a clear neck
    cv2.ellipse(img, (500, 600), (45, 28), 0, 0, 360, RED, -1)  # a single big oval hold
    cv2.circle(img, (100, 800), 25, RED, -1)  # ordinary single holds, so the median blob size is sensible
    cv2.circle(img, (100, 900), 25, RED, -1)
    split = detect_holds(img, parse_colour("red"))
    merged = detect_holds(img, parse_colour("red"), split_touching=False)
    assert len(merged.holds) == 4 and len(split.holds) == 5
    assert sum(1 for h in split.holds if 250 < h.cy < 350) == 2
    assert sum(1 for h in split.holds if 550 < h.cy < 650) == 1


def test_white_balance_rescues_holds_pushed_out_of_the_hue_window_by_a_colour_cast():
    img = wall_with([(100, 100), (200, 200), (300, 300)], YELLOW)
    cast = np.clip(img.astype(np.float32) * np.array([0.9, 0.75, 1.2], np.float32), 0, 255).astype(
        np.uint8
    )  # B, G, R gains: warm tint
    assert len(detect_holds(cast, parse_colour("yellow"), white_balance=False).holds) < 3
    assert len(detect_holds(cast, parse_colour("yellow"), white_balance=True).holds) == 3


def test_white_balance_is_skipped_when_there_is_no_neutral_wall():
    img = np.full((200, 200, 3), (30, 60, 200), np.uint8)  # a strongly coloured wall everywhere
    assert normalise_white(img) is img


def test_suggest_colours_lists_route_colours_most_common_first():
    img = wall_with([(50, 100), (120, 100), (190, 100), (260, 100)], RED)
    for cx in (60, 140):
        draw_hold(img, cx, 300, 18, BLUE)
    draw_hold(img, 300, 400, 18, GREEN)  # a single hold is not a route
    assert suggest_colours(img) == [("red", 4), ("blue", 2)]


def test_overlay_keeps_shape_and_marks_the_image():
    img = wall_with([(100, 100), (200, 300)], RED)
    out = draw_overlay(img, detect_holds(img, parse_colour("red")))
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_detect_rejects_bad_input():
    with pytest.raises(ValueError):
        detect_holds(np.zeros((10, 10), np.uint8), parse_colour("red"))


# ---- features ----------------------------------------------------------------------------------------------------


def test_route_features_in_metres_for_a_hand_built_detection():
    holds = [
        Hold(100, 900, 400, (0, 0, 0, 0), 1.0),
        Hold(100, 600, 400, (0, 0, 0, 0), 1.0),
        Hold(400, 600, 900, (0, 0, 0, 0), 1.0),
    ]
    f = route_features(Detection(holds, 600, 1000, 1.0, np.zeros((1, 1), np.uint8)), wall_height_m=5.0)  # 0.005 m per pixel
    assert f.n_holds == 3
    assert f.max_step_m == pytest.approx(1.5) and f.mean_step_m == pytest.approx(1.5)  # 300 px each = 1.5 m
    assert f.height_span_m == pytest.approx(1.5)
    assert f.mean_hold_size_m == pytest.approx((20 + 20 + 30) / 3 * 0.005) and f.min_hold_size_m == pytest.approx(0.1)
    assert f.lateral_spread_m == pytest.approx(np.std([100, 100, 400]) * 0.005)


def test_too_few_holds_gives_no_features_and_bad_scale_is_an_error():
    det = Detection([Hold(1, 1, 100, (0, 0, 1, 1), 1.0)] * (MIN_HOLDS - 1), 100, 100, 1.0, np.zeros((1, 1), np.uint8))
    assert route_features(det) is None
    with pytest.raises(ValueError):
        route_features(det, 0)


# ---- synthetic generator and benchmark -------------------------------------------------------------------------------


def test_generator_is_deterministic_and_validates_tier():
    a, b = make_image(7, "hard"), make_image(7, "hard")
    assert np.array_equal(a.bgr, b.bgr) and a.colour == b.colour and len(a.truth) == len(b.truth)
    assert not np.array_equal(a.bgr, make_image(8, "hard").bgr)
    assert make_image(3, "easy", absent=True).truth == []
    with pytest.raises(ValueError):
        make_image(0, "impossible")


def test_matching_is_one_to_one_and_respects_the_radius():
    truth = [(100.0, 100.0, 20.0), (200.0, 100.0, 20.0)]
    assert match([(101, 100), (199, 101)], truth)[0] == 2
    assert match([(150, 100)], truth)[0] == 0  # between two holds, near neither
    assert match([(100, 100), (101, 100)], truth)[0] == 1  # two predictions cannot claim the same hold


def test_benchmark_floors_on_synthetic_walls():
    """Regression floors, set well below what the detector scores, so ordinary changes do not trip them."""
    res = {r.tier: r for r in run_benchmark(6, seed=3)}
    assert set(res) == set(TIERS)
    assert res["easy"].f1 >= 0.97 and res["medium"].f1 >= 0.9 and res["hard"].f1 >= 0.7
    assert res["easy"].mean_err < 4 and all(r.images == 6 for r in res.values())
