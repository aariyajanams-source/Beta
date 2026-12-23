"""End-to-end walk-through against a running server, using only the standard library plus the beta package's synthetic walls.

    beta serve --db /tmp/demo.db --port 8765 &
    python examples/walkthrough.py http://127.0.0.1:8765

It registers two climbers, creates a gym with a problem set, logs sessions, prints stats and the leaderboard, then uploads a
synthetic wall photo and prints the detector's answer. Everything it creates is fictional.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid

import cv2

from beta.vision.synth import make_image


def call(base: str, method: str, path: str, key: str | None = None, body: dict | None = None):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        return {"HTTP": e.code, "detail": json.loads(e.read() or b"{}").get("detail")}


def upload(base: str, key: str, png: bytes, colour: str):
    b = uuid.uuid4().hex
    parts = (
        (
            f'--{b}\r\nContent-Disposition: form-data; name="colour"\r\n\r\n{colour}\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="wall.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        + png
        + f"\r\n--{b}--\r\n".encode()
    )
    req = urllib.request.Request(base + "/api/analyze", data=parts, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={b}")
    req.add_header("X-API-Key", key)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def show(title: str, obj) -> None:
    print(f"\n== {title}")
    print(json.dumps(obj, indent=2))


def main(base: str) -> None:
    tag = uuid.uuid4().hex[:6]
    alex = call(base, "POST", "/api/users", body={"name": f"alex-{tag}"})
    sam = call(base, "POST", "/api/users", body={"name": f"sam-{tag}"})
    ka, ks = alex["api_key"], sam["api_key"]
    print("registered two climbers (keys are shown once and stored hashed)")

    gym = call(base, "POST", "/api/gyms", ka, {"name": f"Demo Boulders {tag}"})
    probs = {}
    for name, grade, colour in [("Slab warmup", "V1", "green"), ("Roof traverse", "V3", "red"), ("Crimp line", "V4", "blue")]:
        probs[name] = call(base, "POST", f"/api/gyms/{gym['id']}/problems", ka, {"name": name, "grade": grade, "colour": colour})
    other = call(base, "POST", f"/api/gyms/{gym['id']}/problems", ks, {"name": "x", "grade": "V1"})
    show("a non-owner cannot add problems", other)

    for key, who, plan in [
        (ka, "alex", [("Slab warmup", 1, True), ("Roof traverse", 3, True), ("Crimp line", 1, True)]),
        (ks, "sam", [("Slab warmup", 2, True), ("Roof traverse", 5, True), ("Crimp line", 6, False)]),
    ]:
        s = call(base, "POST", "/api/sessions", key, {"date": "2026-12-01", "gym_id": gym["id"]})
        for name, attempts, sent in plan:
            r = call(
                base,
                "POST",
                f"/api/sessions/{s['id']}/logs",
                key,
                {"problem_id": probs[name]["id"], "attempts": attempts, "sent": sent},
            )
            assert "id" in r, r
        print(f"logged a session for {who}")

    show("alex: stats", call(base, "GET", "/api/stats", ka))
    show("leaderboard", call(base, "GET", f"/api/gyms/{gym['id']}/leaderboard", ka))
    show("invalid grade is rejected", call(base, "POST", f"/api/gyms/{gym['id']}/problems", ka, {"name": "bad", "grade": "V99"}))

    img = make_image(3, "medium", colour="red")
    ok, png = cv2.imencode(".png", img.bgr)
    assert ok
    res = upload(base, ka, png.tobytes(), "red")
    print(f"\n== photo analysis (synthetic wall, {len(img.truth)} red holds drawn, {len(res['holds'])} found)")
    res["holds"] = res["holds"][:3] + [{"...": f"{len(res['holds']) - 3} more"}]
    res["colours_present"] = res["colours_present"][:3]
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000")
