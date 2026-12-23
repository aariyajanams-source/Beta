import csv
import json

import cv2
import pytest

from beta.cli import run
from beta.vision.features import FEATURE_NAMES
from beta.vision.synth import make_image


def call(*argv):
    lines = []
    code = run([str(a) for a in argv], out=lines.append)
    return code, "\n".join(lines)


@pytest.fixture
def wall(tmp_path):
    s = make_image(21, "easy", colour="blue")
    p = tmp_path / "wall.png"
    cv2.imwrite(str(p), s.bgr)
    return p, s


def test_detect_prints_holds_features_and_an_unvalidated_estimate_and_writes_an_overlay(wall, tmp_path):
    p, s = wall
    code, out = call("detect", p, "--colour", "blue", "--overlay", tmp_path / "o.png")
    assert code == 0 and f"{len(s.truth)} blue holds found" in out and "UNVALIDATED" in out and "max_step_m" in out
    assert cv2.imread(str(tmp_path / "o.png")).shape == s.bgr.shape


def test_detect_json_and_options(wall):
    p, s = wall
    code, out = call("detect", p, "--colour", "blue", "--json", "--wall-height", 3.0)
    d = json.loads(out)
    assert (
        code == 0
        and len(d["holds"]) == len(s.truth)
        and d["features"]["wall_height_m"] == 3.0
        and d["estimate"]["validated"] is False
    )
    assert call("detect", p, "--colour", "blue", "--no-white-balance", "--hue-tol", 20)[0] == 0


def test_detect_reports_problems_as_errors(wall, tmp_path):
    p, _ = wall
    assert call("detect", p, "--colour", "teal")[0] == 1
    with pytest.raises(SystemExit, match="cannot read"):
        call("detect", tmp_path / "missing.png", "--colour", "red")
    bad = tmp_path / "x.gif"
    bad.write_bytes(b"GIF89a" + b"\x00" * 30)
    with pytest.raises(SystemExit, match="PNG and JPEG"):
        call("detect", bad, "--colour", "red")
    code, out = call("detect", p, "--colour", "blue", "--wall-height", 0)
    assert code == 1 and "wall_height_m must be positive" in out


def test_colours_lists_route_colours(wall):
    p, s = wall
    code, out = call("colours", p)
    assert code == 0 and "blue" in out


def test_synth_writes_images_with_known_names(tmp_path):
    code, out = call("synth", "--out", tmp_path / "w", "--n", 2, "--tier", "easy", "--seed", 4)
    assert code == 0 and len(list((tmp_path / "w").glob("*.png"))) == 2 and "wrote wall_easy_4_" in out


def test_bench_json_has_a_row_per_tier():
    code, out = call("bench", "--n", 3, "--seed", 2, "--json")
    rows = json.loads(out)
    assert code == 0 and [r["tier"] for r in rows] == ["easy", "medium", "hard"] and all(r["images"] == 3 for r in rows)
    code, text = call("bench", "--n", 3, "--seed", 2)
    assert "precision" in text and "synthetic drawn walls" in text


def test_features_then_train_workflow(wall, tmp_path):
    p, _ = wall
    code, out = call("features", p, "--colour", "blue", "--grade", "V4", "--header")
    assert code == 0 and out.splitlines()[0] == ",".join([*FEATURE_NAMES, "grade"]) and out.splitlines()[1].endswith(",4")
    code, out = call("features", p, "--colour", "teal")
    assert code == 1 and "unknown colour" in out

    rows = []
    for i in range(30):
        s = make_image(100 + i, "easy", colour="red")
        pth = tmp_path / f"r{i}.png"
        cv2.imwrite(str(pth), s.bgr)
        _, line = call("features", pth, "--colour", "red", "--grade", f"V{i % 6 + 1}")
        rows.append(line.split(","))
    with open(tmp_path / "train.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([*FEATURE_NAMES, "grade"])
        w.writerows(rows)
    code, out = call("train", tmp_path / "train.csv", "--out", tmp_path / "model.json")
    # the grades here are arbitrary labels unrelated to the geometry, so whether the model "beats the baseline" is chance;
    # this test only checks the workflow
    assert "leave-one-out MAE" in out and (tmp_path / "model.json").exists()
    assert code in (0, 3) and ("does NOT beat" in out or "beats" in out)


def test_train_refuses_too_little_data(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(",".join([*FEATURE_NAMES, "grade"]) + "\n" + ",".join(["1"] * len(FEATURE_NAMES)) + ",3\n")
    code, out = call("train", p, "--out", tmp_path / "m.json")
    assert code == 1 and "at least 30" in out and not (tmp_path / "m.json").exists()
