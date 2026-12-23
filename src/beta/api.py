"""The HTTP API: accounts, gyms, problems, sessions, logs, statistics, leaderboards and photo analysis."""

import hashlib
import secrets
import sqlite3
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__, stats
from .db import connect, init_db
from .grade_model import Estimator, LinearEstimator, PriorEstimator
from .grades import format_grade, parse_grade
from .imageio import ImageRejected, decode, encode_png
from .vision.colours import UnsupportedColour, parse_colour
from .vision.features import route_features
from .vision.holds import detect_holds, draw_overlay, suggest_colours

STATIC = Path(__file__).parent / "static"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class UserIn(Strict):
    name: str = Field(min_length=1, max_length=40)


class GymIn(Strict):
    name: str = Field(min_length=1, max_length=60)


class ProblemIn(Strict):
    name: str = Field(min_length=1, max_length=60)
    grade: str | int
    colour: str = Field(default="", max_length=20)
    wall: str = Field(default="", max_length=40)

    @field_validator("grade")
    @classmethod
    def _grade(cls, v: str | int) -> str | int:
        parse_grade(v)
        return v


class ProblemPatch(Strict):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    grade: str | int | None = None
    colour: str | None = Field(default=None, max_length=20)
    wall: str | None = Field(default=None, max_length=40)
    active: bool | None = None

    @field_validator("grade")
    @classmethod
    def _grade(cls, v: str | int | None) -> str | int | None:
        if v is not None:
            parse_grade(v)
        return v


class SessionIn(Strict):
    gym_id: int
    date: str | None = None
    notes: str = Field(default="", max_length=500)


class LogIn(Strict):
    problem_id: int | None = None
    label: str = Field(default="", max_length=60)
    grade: str | int | None = None
    attempts: int = Field(ge=1, le=200)
    sent: bool

    @field_validator("grade")
    @classmethod
    def _grade(cls, v: str | int | None) -> str | int | None:
        if v is not None:
            parse_grade(v)
        return v


class LogPatch(Strict):
    attempts: int | None = Field(default=None, ge=1, le=200)
    sent: bool | None = None


def create_app(db_path: str | Path, *, model_path: str | Path | None = None) -> FastAPI:
    init_db(db_path)
    estimator: Estimator = LinearEstimator.load(model_path) if model_path else PriorEstimator()
    app = FastAPI(title="Beta", version=__version__, description="Bouldering tracker with a classical-CV route finder.")

    def get_db() -> Iterator[sqlite3.Connection]:
        db = connect(db_path)
        try:
            yield db
        finally:
            db.close()

    DB = Annotated[sqlite3.Connection, Depends(get_db)]

    def current_user(db: DB, x_api_key: Annotated[str | None, Header()] = None) -> sqlite3.Row:
        if not x_api_key:
            raise HTTPException(401, "missing X-API-Key header")
        row = db.execute("SELECT * FROM users WHERE key_hash = ?", (_hash_key(x_api_key),)).fetchone()
        if row is None:
            raise HTTPException(401, "invalid API key")
        return row

    User = Annotated[sqlite3.Row, Depends(current_user)]

    def parse_date(text: str | None) -> str:
        if text is None:
            return date.today().isoformat()
        try:
            d = date.fromisoformat(text)
        except ValueError:
            raise HTTPException(422, "date must look like 2026-12-31") from None
        if d > date.today() + timedelta(days=1):
            raise HTTPException(422, "date is in the future")
        return d.isoformat()

    def gym_or_404(db: sqlite3.Connection, gym_id: int) -> sqlite3.Row:
        g = db.execute("SELECT * FROM gyms WHERE id = ?", (gym_id,)).fetchone()
        if g is None:
            raise HTTPException(404, "gym not found")
        return g

    def own_session(db: sqlite3.Connection, user: sqlite3.Row, sid: int) -> sqlite3.Row:
        s = db.execute("SELECT * FROM sessions WHERE id = ? AND user_id = ?", (sid, user["id"])).fetchone()
        if s is None:
            raise HTTPException(404, "session not found")  # also the answer for someone else's session: do not reveal it exists
        return s

    def log_json(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "session_id": r["session_id"],
            "problem_id": r["problem_id"],
            "label": r["label"],
            "grade": format_grade(r["grade_v"]),
            "attempts": r["attempts"],
            "sent": bool(r["sent"]),
        }

    def problem_json(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "gym_id": r["gym_id"],
            "name": r["name"],
            "grade": format_grade(r["grade_v"]),
            "colour": r["colour"],
            "wall": r["wall"],
            "active": bool(r["active"]),
        }

    # accounts and gyms -------------------------------------------------------------------------------------------
    @app.post("/api/users", status_code=201)
    def register(body: UserIn, db: DB):
        key = secrets.token_urlsafe(32)
        try:
            with db:
                cur = db.execute(
                    "INSERT INTO users(name, key_hash, created_at) VALUES (?,?,?)", (body.name, _hash_key(key), _now())
                )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "that name is taken") from None
        return {"id": cur.lastrowid, "name": body.name, "api_key": key, "note": "store this key now; it cannot be shown again"}

    @app.get("/api/me")
    def me(user: User):
        return {"id": user["id"], "name": user["name"]}

    @app.post("/api/gyms", status_code=201)
    def create_gym(body: GymIn, db: DB, user: User):
        try:
            with db:
                cur = db.execute("INSERT INTO gyms(name, owner_id, created_at) VALUES (?,?,?)", (body.name, user["id"], _now()))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "a gym with that name exists") from None
        return {"id": cur.lastrowid, "name": body.name, "owner": user["name"]}

    @app.get("/api/gyms")
    def list_gyms(db: DB, user: User):
        rows = db.execute(
            "SELECT g.id, g.name, u.name AS owner FROM gyms g JOIN users u ON u.id = g.owner_id ORDER BY g.name"
        ).fetchall()
        return [dict(r) | {"is_owner": r["owner"] == user["name"]} for r in rows]

    # problems ----------------------------------------------------------------------------------------------------
    @app.post("/api/gyms/{gym_id}/problems", status_code=201)
    def add_problem(gym_id: int, body: ProblemIn, db: DB, user: User):
        gym = gym_or_404(db, gym_id)
        if gym["owner_id"] != user["id"]:
            raise HTTPException(403, "only the gym owner can set problems")
        try:
            with db:
                cur = db.execute(
                    "INSERT INTO problems(gym_id, name, grade_v, colour, wall, active, created_at) VALUES (?,?,?,?,?,1,?)",
                    (gym_id, body.name, parse_grade(body.grade), body.colour, body.wall, _now()),
                )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "this gym already has a problem with that name") from None
        return problem_json(db.execute("SELECT * FROM problems WHERE id = ?", (cur.lastrowid,)).fetchone())

    @app.get("/api/gyms/{gym_id}/problems")
    def list_problems(
        gym_id: int, db: DB, user: User, grade: str | None = None, active: bool | None = True, colour: str | None = None
    ):
        gym_or_404(db, gym_id)
        q, args = "SELECT * FROM problems WHERE gym_id = ?", [gym_id]
        if grade is not None:
            try:
                q += " AND grade_v = ?"
                args.append(parse_grade(grade))
            except ValueError as e:
                raise HTTPException(422, str(e)) from None
        if active is not None:
            q += " AND active = ?"
            args.append(int(active))
        if colour:
            q += " AND colour = ? COLLATE NOCASE"
            args.append(colour)
        return [problem_json(r) for r in db.execute(q + " ORDER BY grade_v, name", args)]

    @app.patch("/api/problems/{problem_id}")
    def edit_problem(problem_id: int, body: ProblemPatch, db: DB, user: User):
        p = db.execute(
            "SELECT p.*, g.owner_id FROM problems p JOIN gyms g ON g.id = p.gym_id WHERE p.id = ?", (problem_id,)
        ).fetchone()
        if p is None:
            raise HTTPException(404, "problem not found")
        if p["owner_id"] != user["id"]:
            raise HTTPException(403, "only the gym owner can edit problems")
        changes = body.model_dump(exclude_unset=True)
        if "grade" in changes:
            if changes["grade"] is None:
                raise HTTPException(422, "grade cannot be null")
            changes["grade_v"] = parse_grade(changes.pop("grade"))
        for k in ("name", "active"):
            if k in changes and changes[k] is None:
                raise HTTPException(422, f"{k} cannot be null")
        if "active" in changes:
            changes["active"] = int(changes["active"])
        if changes:
            cols = ", ".join(f"{k} = ?" for k in changes)  # keys come from the model's fixed field names, never from the client
            try:
                with db:
                    db.execute(f"UPDATE problems SET {cols} WHERE id = ?", [*changes.values(), problem_id])
            except sqlite3.IntegrityError:
                raise HTTPException(409, "this gym already has a problem with that name") from None
        return problem_json(db.execute("SELECT * FROM problems WHERE id = ?", (problem_id,)).fetchone())

    # sessions and logs -------------------------------------------------------------------------------------------
    @app.post("/api/sessions", status_code=201)
    def start_session(body: SessionIn, db: DB, user: User):
        gym_or_404(db, body.gym_id)
        d = parse_date(body.date)
        with db:
            cur = db.execute(
                "INSERT INTO sessions(user_id, gym_id, date, notes, created_at) VALUES (?,?,?,?,?)",
                (user["id"], body.gym_id, d, body.notes, _now()),
            )
        return {"id": cur.lastrowid, "gym_id": body.gym_id, "date": d, "notes": body.notes}

    @app.get("/api/sessions")
    def my_sessions(db: DB, user: User, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        rows = db.execute(
            "SELECT s.id, s.date, s.notes, g.name AS gym, COUNT(l.id) AS logs, COALESCE(SUM(l.sent), 0) AS sends "
            "FROM sessions s JOIN gyms g ON g.id = s.gym_id LEFT JOIN logs l ON l.session_id = s.id "
            "WHERE s.user_id = ? GROUP BY s.id ORDER BY s.date DESC, s.id DESC LIMIT ? OFFSET ?",
            (user["id"], limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: int, db: DB, user: User):
        s = own_session(db, user, session_id)
        logs = db.execute("SELECT * FROM logs WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        return {"id": s["id"], "gym_id": s["gym_id"], "date": s["date"], "notes": s["notes"], "logs": [log_json(r) for r in logs]}

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def delete_session(session_id: int, db: DB, user: User):
        own_session(db, user, session_id)
        with db:
            db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/logs", status_code=201)
    def add_log(session_id: int, body: LogIn, db: DB, user: User):
        s = own_session(db, user, session_id)
        if body.problem_id is not None:
            p = db.execute("SELECT * FROM problems WHERE id = ?", (body.problem_id,)).fetchone()
            if p is None or p["gym_id"] != s["gym_id"]:
                raise HTTPException(422, "that problem does not belong to the gym of this session")
            if not p["active"]:
                raise HTTPException(409, "that problem has been taken down")
            if body.grade is not None and parse_grade(body.grade) != p["grade_v"]:
                raise HTTPException(422, "grade does not match the problem; leave grade out when logging a gym problem")
            grade, label = p["grade_v"], p["name"]
        else:
            if body.grade is None:
                raise HTTPException(422, "give either a problem_id or a grade")
            grade, label = parse_grade(body.grade), body.label
        with db:
            cur = db.execute(
                "INSERT INTO logs(session_id, user_id, problem_id, label, grade_v, attempts, sent, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (session_id, user["id"], body.problem_id, label, grade, body.attempts, int(body.sent), _now()),
            )
        return log_json(db.execute("SELECT * FROM logs WHERE id = ?", (cur.lastrowid,)).fetchone())

    @app.patch("/api/logs/{log_id}")
    def edit_log(log_id: int, body: LogPatch, db: DB, user: User):
        r = db.execute("SELECT * FROM logs WHERE id = ? AND user_id = ?", (log_id, user["id"])).fetchone()
        if r is None:
            raise HTTPException(404, "log not found")
        attempts = body.attempts if body.attempts is not None else r["attempts"]
        sent = int(body.sent) if body.sent is not None else r["sent"]
        with db:
            db.execute("UPDATE logs SET attempts = ?, sent = ? WHERE id = ?", (attempts, sent, log_id))
        return log_json(db.execute("SELECT * FROM logs WHERE id = ?", (log_id,)).fetchone())

    @app.delete("/api/logs/{log_id}", status_code=204)
    def delete_log(log_id: int, db: DB, user: User):
        cur = db.execute("DELETE FROM logs WHERE id = ? AND user_id = ?", (log_id, user["id"]))
        db.commit()
        if cur.rowcount == 0:
            raise HTTPException(404, "log not found")
        return Response(status_code=204)

    # statistics --------------------------------------------------------------------------------------------------
    @app.get("/api/stats")
    def my_stats(db: DB, user: User):
        return stats.user_stats(db, user["id"])

    @app.get("/api/gyms/{gym_id}/leaderboard")
    def gym_leaderboard(gym_id: int, db: DB, user: User, since: str | None = None, until: str | None = None):
        gym_or_404(db, gym_id)
        for v in (since, until):
            if v is not None:
                try:
                    date.fromisoformat(v)
                except ValueError:
                    raise HTTPException(422, "since/until must look like 2026-12-31") from None
        return stats.leaderboard(db, gym_id, since, until)

    # photo analysis ----------------------------------------------------------------------------------------------
    def analyse(file: UploadFile, colour: str, wall_height_m: float, hue_tol: float | None):
        if not 0.5 <= wall_height_m <= 20:
            raise HTTPException(422, "wall_height_m must be between 0.5 and 20")
        if hue_tol is not None and not 3 <= hue_tol <= 30:
            raise HTTPException(422, "hue_tol must be between 3 and 30 degrees")
        try:
            spec = parse_colour(colour, hue_tol)
            img = decode(file.file.read(8 * 1024 * 1024 + 1))
        except UnsupportedColour as e:
            raise HTTPException(422, str(e)) from None
        except ImageRejected as e:
            raise HTTPException(e.status, str(e)) from None
        return img, spec, detect_holds(img, spec)

    @app.post("/api/analyze")
    def analyze(
        user: User,
        file: Annotated[UploadFile, File()],
        colour: Annotated[str, Form()],
        wall_height_m: Annotated[float, Form()] = 4.5,
        hue_tol: Annotated[float | None, Form()] = None,
    ):
        img, spec, det = analyse(file, colour, wall_height_m, hue_tol)
        feats = route_features(det, wall_height_m)
        est = estimator.estimate(feats).as_dict() if feats else None
        h, w = det.height, det.width
        return {
            "image": {"width": w, "height": h},
            "colour": spec.name,
            "holds": [
                {
                    "order": i,
                    "x": round(hd.cx / w, 4),
                    "y": round(hd.cy / h, 4),
                    "area_frac": round(hd.area / (w * h), 5),
                    "solidity": round(hd.solidity, 3),
                }
                for i, hd in enumerate(det.holds, start=1)
            ],
            "features": feats.as_dict() if feats else None,
            "estimate": est,
            "notes": []
            if feats
            else ["fewer than 3 holds of this colour were found, so no features or grade estimate were computed"],
            "colours_present": [{"colour": c, "blobs": n} for c, n in suggest_colours(img)],
            "scale_assumption": f"wall_height_m={wall_height_m} converts pixels to metres; it is your input, not measured",
        }

    @app.post("/api/analyze/overlay")
    def analyze_overlay(
        user: User,
        file: Annotated[UploadFile, File()],
        colour: Annotated[str, Form()],
        hue_tol: Annotated[float | None, Form()] = None,
    ):
        img, _, det = analyse(file, colour, 4.5, hue_tol)
        return Response(encode_png(draw_overlay(img, det)), media_type="image/png")

    # UI and health -----------------------------------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "estimator": type(estimator).__name__}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
