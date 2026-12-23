import struct
import time

import cv2
import numpy as np
import pytest

from beta.imageio import ImageRejected, decode, peek_size
from beta.vision.synth import make_image

from .conftest import Who, add_problem, flat_wall, png_bytes


def start_session(client, who, gym, date="2026-11-02", notes=""):
    r = client.post("/api/sessions", json={"gym_id": gym, "date": date, "notes": notes}, headers=who.h)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def log(client, who, sid, expect=201, **body):
    r = client.post(f"/api/sessions/{sid}/logs", json=body, headers=who.h)
    assert r.status_code == expect, r.text
    return r.json()


# ---- accounts and auth -----------------------------------------------------------------------------------------


def test_register_returns_a_key_once_and_the_key_authenticates(client):
    r = client.post("/api/users", json={"name": "  mo  "})
    assert r.status_code == 201 and r.json()["name"] == "mo" and len(r.json()["api_key"]) >= 40
    key = r.json()["api_key"]
    assert client.get("/api/me", headers={"X-API-Key": key}).json()["name"] == "mo"
    assert client.post("/api/users", json={"name": "MO"}).status_code == 409  # names are case-insensitive
    assert client.post("/api/users", json={"name": ""}).status_code == 422
    assert client.post("/api/users", json={"name": "x", "admin": True}).status_code == 422  # unknown fields are rejected


def test_keys_are_stored_hashed(client, tmp_path):
    import sqlite3

    key = client.post("/api/users", json={"name": "mo"}).json()["api_key"]
    db = sqlite3.connect(tmp_path / "beta.db")
    stored = db.execute("SELECT key_hash FROM users").fetchone()[0]
    assert key not in stored and len(stored) == 64


@pytest.mark.parametrize(
    "method, path",
    [("get", "/api/me"), ("get", "/api/stats"), ("get", "/api/gyms"), ("post", "/api/sessions"), ("post", "/api/analyze")],
)
def test_every_data_endpoint_needs_a_valid_key(client, method, path):
    assert getattr(client, method)(path).status_code == 401
    assert getattr(client, method)(path, headers={"X-API-Key": "nope"}).status_code == 401


# ---- gyms and problems -----------------------------------------------------------------------------------------


def test_only_the_gym_owner_sets_and_edits_problems(client, owner, alice, gym):
    pid = add_problem(client, owner, gym, "Warm up", "V1", colour="green", wall="cave")
    assert client.post(f"/api/gyms/{gym}/problems", json={"name": "x", "grade": "V1"}, headers=alice.h).status_code == 403
    assert client.patch(f"/api/problems/{pid}", json={"grade": "V2"}, headers=alice.h).status_code == 403
    r = client.patch(f"/api/problems/{pid}", json={"grade": "V2", "colour": "blue"}, headers=owner.h)
    assert r.json()["grade"] == "V2" and r.json()["colour"] == "blue" and r.json()["name"] == "Warm up"
    assert client.get(f"/api/gyms/{gym}/problems", headers=alice.h).json()[0]["id"] == pid  # anyone can read


def test_problem_validation_and_uniqueness(client, owner, gym):
    add_problem(client, owner, gym, "Slab", "V0")
    for body in ({"name": "slab", "grade": "V1"},):
        assert client.post(f"/api/gyms/{gym}/problems", json=body, headers=owner.h).status_code == 409
    for grade in ("V18", "6a", "", -1):
        assert client.post(f"/api/gyms/{gym}/problems", json={"name": "n", "grade": grade}, headers=owner.h).status_code == 422
    assert client.post("/api/gyms/999/problems", json={"name": "n", "grade": "V1"}, headers=owner.h).status_code == 404
    pid = add_problem(client, owner, gym, "Other", "V3")
    assert client.patch(f"/api/problems/{pid}", json={"name": "SLAB"}, headers=owner.h).status_code == 409
    assert client.patch(f"/api/problems/{pid}", json={"grade": None}, headers=owner.h).status_code == 422
    assert client.patch("/api/problems/999", json={"active": False}, headers=owner.h).status_code == 404


def test_listing_filters_and_taking_a_problem_down(client, owner, alice, gym):
    a = add_problem(client, owner, gym, "A", "V2", colour="red")
    add_problem(client, owner, gym, "B", "V4", colour="blue")
    names = lambda **q: [p["name"] for p in client.get(f"/api/gyms/{gym}/problems", params=q, headers=alice.h).json()]  # noqa: E731
    assert names() == ["A", "B"] and names(grade="V4") == ["B"] and names(colour="RED") == ["A"]
    client.patch(f"/api/problems/{a}", json={"active": False}, headers=owner.h)
    assert names() == ["B"] and names(active="false") == ["A"]
    assert client.get(f"/api/gyms/{gym}/problems?grade=Z9", headers=alice.h).status_code == 422


def test_gym_names_are_unique_and_listing_shows_ownership(client, owner, alice, gym):
    assert client.post("/api/gyms", json={"name": "boulder barn"}, headers=alice.h).status_code == 409
    g = client.get("/api/gyms", headers=owner.h).json()[0]
    assert g["is_owner"] is True and client.get("/api/gyms", headers=alice.h).json()[0]["is_owner"] is False


# ---- sessions and logs -----------------------------------------------------------------------------------------


def test_log_rules(client, owner, alice, gym):
    p1 = add_problem(client, owner, gym, "P1", "V2")
    other_gym = client.post("/api/gyms", json={"name": "Other"}, headers=owner.h).json()["id"]
    p_other = add_problem(client, owner, other_gym, "Elsewhere", "V2")
    sid = start_session(client, alice, gym)

    ok = log(client, alice, sid, problem_id=p1, attempts=2, sent=True)
    assert ok["grade"] == "V2" and ok["label"] == "P1"  # grade and label come from the problem
    log(client, alice, sid, problem_id=p1, grade="V3", attempts=1, sent=True, expect=422)  # contradicts the problem
    log(client, alice, sid, problem_id=p_other, attempts=1, sent=True, expect=422)  # a different gym's problem
    log(client, alice, sid, problem_id=999, attempts=1, sent=True, expect=422)
    log(client, alice, sid, attempts=1, sent=True, expect=422)  # neither a problem nor a grade
    log(client, alice, sid, grade="V3", attempts=0, sent=True, expect=422)
    log(client, alice, sid, grade="V3", attempts=201, sent=True, expect=422)
    log(client, alice, sid, grade="V99", attempts=1, sent=True, expect=422)
    free = log(client, alice, sid, grade="V3", label="yellow arete", attempts=1, sent=False)
    assert free["problem_id"] is None and free["grade"] == "V3"

    client.patch(f"/api/problems/{p1}", json={"active": False}, headers=owner.h)
    log(client, alice, sid, problem_id=p1, attempts=1, sent=True, expect=409)  # taken down
    # history keeps the grade it was logged at, even if the gym later regrades
    p2 = add_problem(client, owner, gym, "P2", "V4")
    log(client, alice, sid, problem_id=p2, attempts=1, sent=True)
    client.patch(f"/api/problems/{p2}", json={"grade": "V6"}, headers=owner.h)
    grades = [entry["grade"] for entry in client.get(f"/api/sessions/{sid}", headers=alice.h).json()["logs"]]
    assert grades == ["V2", "V3", "V4"]


def test_dates_are_validated(client, alice, gym):
    for bad in ("tomorrow", "2026-13-01", "2999-01-01"):
        assert client.post("/api/sessions", json={"gym_id": gym, "date": bad}, headers=alice.h).status_code == 422
    assert client.post("/api/sessions", json={"gym_id": 999}, headers=alice.h).status_code == 404
    default = client.post("/api/sessions", json={"gym_id": gym}, headers=alice.h)
    assert default.status_code == 201 and len(default.json()["date"]) == 10


def test_users_cannot_see_or_change_each_others_data(client, owner, alice, bob, gym):
    sid = start_session(client, alice, gym)
    entry = log(client, alice, sid, grade="V2", attempts=1, sent=True)
    assert client.get(f"/api/sessions/{sid}", headers=bob.h).status_code == 404
    assert client.delete(f"/api/sessions/{sid}", headers=bob.h).status_code == 404
    assert (
        client.post(f"/api/sessions/{sid}/logs", json={"grade": "V1", "attempts": 1, "sent": True}, headers=bob.h).status_code
        == 404
    )
    assert client.patch(f"/api/logs/{entry['id']}", json={"sent": False}, headers=bob.h).status_code == 404
    assert client.delete(f"/api/logs/{entry['id']}", headers=bob.h).status_code == 404
    assert client.get("/api/sessions", headers=bob.h).json() == []
    assert client.get(f"/api/sessions/{sid}", headers=alice.h).status_code == 200


def test_edit_and_delete_logs_and_sessions(client, alice, gym):
    sid = start_session(client, alice, gym)
    e = log(client, alice, sid, grade="V2", attempts=3, sent=False)
    r = client.patch(f"/api/logs/{e['id']}", json={"attempts": 4, "sent": True}, headers=alice.h)
    assert r.json()["attempts"] == 4 and r.json()["sent"] is True
    assert client.patch(f"/api/logs/{e['id']}", json={"attempts": 0}, headers=alice.h).status_code == 422
    assert client.delete(f"/api/logs/{e['id']}", headers=alice.h).status_code == 204
    assert client.delete(f"/api/logs/{e['id']}", headers=alice.h).status_code == 404
    log(client, alice, sid, grade="V1", attempts=1, sent=True)
    assert client.delete(f"/api/sessions/{sid}", headers=alice.h).status_code == 204
    assert client.get("/api/stats", headers=alice.h).json()["logs"] == 0  # the logs went with the session


def test_session_listing_is_paged_newest_first(client, alice, gym):
    for d in ("2026-11-01", "2026-11-03", "2026-11-02"):
        start_session(client, alice, gym, d)
    rows = client.get("/api/sessions?limit=2", headers=alice.h).json()
    assert [r["date"] for r in rows] == ["2026-11-03", "2026-11-02"]
    assert [r["date"] for r in client.get("/api/sessions?limit=2&offset=2", headers=alice.h).json()] == ["2026-11-01"]
    assert client.get("/api/sessions?limit=0", headers=alice.h).status_code == 422


# ---- statistics and leaderboard -------------------------------------------------------------------------------


def build_alice_history(client, owner, alice, gym):
    p1, p2 = add_problem(client, owner, gym, "P1", "V2"), add_problem(client, owner, gym, "P2", "V4")
    s1 = start_session(client, alice, gym, "2026-11-02")
    log(client, alice, s1, problem_id=p1, attempts=1, sent=True)
    log(client, alice, s1, problem_id=p2, attempts=5, sent=False)
    log(client, alice, s1, grade="V3", label="Yellow Arete", attempts=2, sent=True)
    s2 = start_session(client, alice, gym, "2026-11-09")
    log(client, alice, s2, problem_id=p2, attempts=3, sent=True)
    log(client, alice, s2, problem_id=p1, attempts=2, sent=True)  # a repeat send of P1
    log(client, alice, s2, grade="V3", label="yellow arete", attempts=1, sent=True)  # the same free-text problem, different case
    return p1, p2


def test_stats_match_hand_computed_values(client, owner, alice, gym):
    build_alice_history(client, owner, alice, gym)
    s = client.get("/api/stats", headers=alice.h).json()
    assert (s["sessions"], s["logs"], s["sends"], s["distinct_problems_sent"]) == (2, 6, 5, 3)
    assert s["hardest_send"] == "V4" and s["flash_rate"] == 0.4
    assert s["pyramid"] == {"V4": 1, "V3": 1, "V2": 1}
    assert list(s["pyramid"]) == ["V4", "V3", "V2"]  # hardest first
    by = {g["grade"]: g for g in s["by_grade"]}
    assert by["V2"] == {"grade": "V2", "logs": 2, "sends": 2, "send_rate": 1.0, "avg_attempts_to_send": 1.5}
    assert by["V4"]["send_rate"] == 0.5 and by["V4"]["avg_attempts_to_send"] == 3.0
    assert s["weekly"] == [
        {"week": "2026-W45", "logs": 3, "sends": 2, "attempts": 8},
        {"week": "2026-W46", "logs": 3, "sends": 3, "attempts": 6},
    ]


def test_stats_for_a_new_user_are_empty_not_errors(client, bob):
    s = client.get("/api/stats", headers=bob.h).json()
    assert s["sends"] == 0 and s["hardest_send"] is None and s["flash_rate"] is None and s["pyramid"] == {} and s["weekly"] == []


def test_leaderboard_points_ranks_ties_and_windows(client, owner, alice, bob, gym):
    p1, p2 = build_alice_history(client, owner, alice, gym)
    p3 = add_problem(client, owner, gym, "P3", "V4")
    carol = Who(client, "carol")
    sb = start_session(client, bob, gym, "2026-11-05")
    log(client, bob, sb, problem_id=p2, attempts=1, sent=True)  # flash V4 = 600
    log(client, bob, sb, problem_id=p3, attempts=2, sent=True)  # 500
    log(client, bob, sb, problem_id=p1, attempts=4, sent=True)  # 300
    sc = start_session(client, carol, gym, "2026-11-06")
    log(client, carol, sc, problem_id=p1, attempts=1, sent=True)  # flash V2 = 360
    log(client, carol, sc, problem_id=p2, attempts=3, sent=True)  # 500
    board = client.get(f"/api/gyms/{gym}/leaderboard", headers=alice.h).json()
    assert [(r["rank"], r["user"], r["points"], r["sends"]) for r in board] == [
        (1, "bob", 1400, 3),
        (2, "alice", 860, 2),
        (2, "carol", 860, 2),
    ]
    assert board[1]["flashes"] == 1 and board[1]["hardest"] == "V4"  # alice's free-text sends never count
    windowed = client.get(f"/api/gyms/{gym}/leaderboard", params={"since": "2026-11-09"}, headers=alice.h).json()
    assert [(r["user"], r["points"]) for r in windowed] == [("alice", 800)]
    assert client.get(f"/api/gyms/{gym}/leaderboard", params={"until": "2026-11-01"}, headers=alice.h).json() == []
    assert client.get(f"/api/gyms/{gym}/leaderboard", params={"since": "soon"}, headers=alice.h).status_code == 422


def test_best_attempt_counts_when_a_problem_is_sent_twice(client, owner, alice, gym):
    p = add_problem(client, owner, gym, "P", "V3")
    sid = start_session(client, alice, gym)
    log(client, alice, sid, problem_id=p, attempts=4, sent=True)
    log(client, alice, sid, problem_id=p, attempts=1, sent=True)
    log(client, alice, sid, problem_id=p, attempts=2, sent=True)
    (row,) = client.get(f"/api/gyms/{gym}/leaderboard", headers=alice.h).json()
    assert row["points"] == 480 and row["sends"] == 1  # one flash, counted once


# ---- photo analysis ----------------------------------------------------------------------------------------------


def upload(client, who, data, colour="red", path="/api/analyze", filename="wall.png", **extra):
    return client.post(
        path, headers=who.h, files={"file": (filename, data, "application/octet-stream")}, data={"colour": colour, **extra}
    )


def test_analyze_a_synthetic_wall(client, alice):
    s = make_image(11, "easy", colour="green")
    r = upload(client, alice, png_bytes(s.bgr), colour="green", wall_height_m="4.5")
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["holds"]) == len(s.truth) and d["image"] == {"width": 1000, "height": 1400}
    assert [h["order"] for h in d["holds"]] == list(range(1, len(d["holds"]) + 1))
    ys = [h["y"] for h in d["holds"]]
    assert ys == sorted(ys, reverse=True) and all(
        0 <= h["x"] <= 1 and 0 <= h["y"] <= 1 for h in d["holds"]
    )  # bottom first, normalised
    assert d["features"]["n_holds"] == len(s.truth) and d["features"]["wall_height_m"] == 4.5
    e = d["estimate"]
    assert e["validated"] is False and "hand-set" in e["basis"] and e["grade"].startswith("V")
    assert any(c["colour"] == "green" for c in d["colours_present"]) and "your input" in d["scale_assumption"]


def test_analyze_with_too_few_holds_says_so(client, alice):
    r = upload(client, alice, png_bytes(flat_wall()), colour="blue")
    d = r.json()
    assert r.status_code == 200 and d["holds"] == [] and d["estimate"] is None and d["features"] is None and d["notes"]


def test_overlay_returns_a_png_of_the_same_size(client, alice):
    s = make_image(5, "easy", colour="red")
    r = upload(client, alice, png_bytes(s.bgr), colour="red", path="/api/analyze/overlay")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == s.bgr.shape


def test_analyze_rejects_bad_input_with_the_right_status(client, alice):
    png = png_bytes(flat_wall())
    assert upload(client, alice, png, colour="teal").status_code == 422
    assert upload(client, alice, png, colour="#808080").status_code == 422  # grey cannot be separated by hue
    assert upload(client, alice, png, wall_height_m="0").status_code == 422
    assert upload(client, alice, png, wall_height_m="50").status_code == 422
    assert upload(client, alice, png, hue_tol="1").status_code == 422
    assert upload(client, alice, b"GIF89a" + b"\x00" * 50).status_code == 415
    assert upload(client, alice, b"not an image at all").status_code == 415
    assert (
        upload(
            client, alice, b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 100, 100) + b"junk"
        ).status_code
        == 422
    )
    assert upload(client, alice, b"\xff\xd8\xff\xe0" + b"\x00" * 6).status_code == 422  # a truncated JPEG header
    huge_dims = (
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 20000, 20000) + b"\x08\x02\x00\x00\x00"
    )
    assert upload(client, alice, huge_dims).status_code == 413  # a decompression bomb is refused before decoding
    assert upload(client, alice, b"\x89PNG\r\n\x1a\n" + b"\x00" * (9 * 1024 * 1024)).status_code == 413
    r = client.post("/api/analyze", headers=alice.h, data={"colour": "red"})
    assert r.status_code == 422  # no file


def test_peek_size_reads_png_and_jpeg_headers_without_decoding():
    img = np.zeros((200, 300, 3), np.uint8)
    assert peek_size(png_bytes(img)) == (300, 200)
    ok, jpg = cv2.imencode(".jpg", img)
    assert ok and peek_size(jpg.tobytes()) == (300, 200)
    with pytest.raises(ImageRejected):
        decode(b"RIFF....WEBP")


# ---- misc --------------------------------------------------------------------------------------------------------


def test_health_and_ui(client):
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "BETA" in r.text and "not validated" in r.text.lower()


def test_a_trained_model_is_used_when_supplied(tmp_path):
    from fastapi.testclient import TestClient

    from beta import grade_model as gm
    from beta.api import create_app
    from beta.vision.features import FEATURE_NAMES

    rng = np.random.default_rng(0)
    X = rng.uniform([4, 0.6, 0.4, 2, 0.1, 0.05, 0.03], [14, 1.8, 1.2, 5, 0.6, 0.15, 0.1], (40, len(FEATURE_NAMES)))
    gm.train(X.tolist(), np.clip(np.round(2 + 3 * X[:, 1] + rng.normal(0, 0.3, 40)), 0, 17).tolist()).save(tmp_path / "m.json")
    c = TestClient(create_app(tmp_path / "b.db", model_path=tmp_path / "m.json"))
    assert c.get("/api/health").json()["estimator"] == "LinearEstimator"
    key = c.post("/api/users", json={"name": "z"}).json()["api_key"]
    s = make_image(2, "easy", colour="purple")
    est = c.post(
        "/api/analyze", headers={"X-API-Key": key}, files={"file": ("w.png", png_bytes(s.bgr))}, data={"colour": "purple"}
    ).json()["estimate"]
    assert "linear model trained on 40 routes" in est["basis"]


def test_real_server_handles_many_concurrent_requests(tmp_path):
    """Regression: the per-request SQLite connection is created, used and closed on different worker threads under a real
    server. TestClient hides this, so run uvicorn for real and hammer it from several threads."""
    import json
    import socket
    import threading
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import uvicorn

    from beta.api import create_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path / "t.db"), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.05)

        def post(i: int) -> int:
            req = urllib.request.Request(
                base + "/api/users", data=json.dumps({"name": f"u{i}"}).encode(), headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                key = json.loads(r.read())["api_key"]
            codes = []
            for _ in range(5):
                req = urllib.request.Request(base + "/api/gyms", headers={"X-API-Key": key})
                with urllib.request.urlopen(req, timeout=10) as r:
                    codes.append(r.status)
            return sum(1 for c in codes if c == 200)

        with ThreadPoolExecutor(8) as pool:
            assert sum(pool.map(post, range(40))) == 200
    finally:
        server.should_exit = True
        thread.join(timeout=10)
