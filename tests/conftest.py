import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from beta.api import create_app


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "beta.db"))


def png_bytes(img) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class Who:
    """A registered user: remembers the key and builds headers."""

    def __init__(self, client, name):
        r = client.post("/api/users", json={"name": name})
        assert r.status_code == 201, r.text
        self.id, self.name, self.key = r.json()["id"], name, r.json()["api_key"]
        self.h = {"X-API-Key": self.key}


@pytest.fixture
def owner(client):
    return Who(client, "setter")


@pytest.fixture
def alice(client):
    return Who(client, "alice")


@pytest.fixture
def bob(client):
    return Who(client, "bob")


@pytest.fixture
def gym(client, owner):
    r = client.post("/api/gyms", json={"name": "Boulder Barn"}, headers=owner.h)
    assert r.status_code == 201
    return r.json()["id"]


def add_problem(client, owner, gym, name, grade, **kw):
    r = client.post(f"/api/gyms/{gym}/problems", json={"name": name, "grade": grade, **kw}, headers=owner.h)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def flat_wall(w=400, h=600, grey=200):
    return np.full((h, w, 3), grey, np.uint8)


def draw_hold(img, cx, cy, r, bgr):
    cv2.circle(img, (cx, cy), r, bgr, -1, cv2.LINE_AA)
