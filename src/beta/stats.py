"""Progress statistics and gym leaderboards, computed from logs."""

from __future__ import annotations

import sqlite3
from datetime import date

from .grades import format_grade, points


def _problem_key(row: sqlite3.Row) -> str:
    """Identity of a problem for 'distinct problems sent'. Free-text logs are keyed by label and grade when they have a label."""
    if row["problem_id"] is not None:
        return f"p{row['problem_id']}"
    if row["label"].strip():
        return f"l:{row['label'].strip().lower()}:{row['grade_v']}"
    return f"x{row['id']}"  # unnamed: cannot be told apart from another log, so each counts on its own


def user_stats(db: sqlite3.Connection, user_id: int) -> dict:
    rows = db.execute(
        "SELECT l.*, s.date FROM logs l JOIN sessions s ON s.id = l.session_id WHERE l.user_id = ? ORDER BY s.date, l.id",
        (user_id,),
    ).fetchall()
    sessions = db.execute("SELECT COUNT(*) FROM sessions WHERE user_id = ?", (user_id,)).fetchone()[0]
    sends = [r for r in rows if r["sent"]]

    best: dict[str, sqlite3.Row] = {}  # per distinct problem, the send with the fewest attempts
    for r in sends:
        k = _problem_key(r)
        if k not in best or r["attempts"] < best[k]["attempts"]:
            best[k] = r
    pyramid: dict[int, int] = {}
    for r in best.values():
        pyramid[r["grade_v"]] = pyramid.get(r["grade_v"], 0) + 1

    by_grade: dict[int, list[sqlite3.Row]] = {}
    for r in rows:
        by_grade.setdefault(r["grade_v"], []).append(r)
    tries = []
    for g in sorted(by_grade):
        rs = by_grade[g]
        s = [r for r in rs if r["sent"]]
        tries.append(
            {
                "grade": format_grade(g),
                "logs": len(rs),
                "sends": len(s),
                "send_rate": round(len(s) / len(rs), 3),
                "avg_attempts_to_send": round(sum(r["attempts"] for r in s) / len(s), 2) if s else None,
            }
        )

    weeks: dict[str, dict[str, int]] = {}
    for r in rows:
        y, w, _ = date.fromisoformat(r["date"]).isocalendar()
        wk = weeks.setdefault(f"{y}-W{w:02d}", {"logs": 0, "sends": 0, "attempts": 0})
        wk["logs"] += 1
        wk["sends"] += r["sent"]
        wk["attempts"] += r["attempts"]

    flashes = sum(1 for r in sends if r["attempts"] == 1)
    return {
        "sessions": sessions,
        "logs": len(rows),
        "sends": len(sends),
        "distinct_problems_sent": len(best),
        "hardest_send": format_grade(max(r["grade_v"] for r in sends)) if sends else None,
        "flash_rate": round(flashes / len(sends), 3) if sends else None,
        "pyramid": {format_grade(g): n for g, n in sorted(pyramid.items(), reverse=True)},
        "by_grade": tries,
        "weekly": [{"week": k, **v} for k, v in sorted(weeks.items())],
    }


def leaderboard(db: sqlite3.Connection, gym_id: int, since: str | None = None, until: str | None = None) -> list[dict]:
    """Points per user over sessions at this gym in [since, until]. Only logs on the gym's own problems count, and each
    problem counts once per user, using the best (fewest-attempt) send."""
    q = (
        "SELECT l.user_id, u.name, l.problem_id, l.grade_v, l.attempts FROM logs l "
        "JOIN sessions s ON s.id = l.session_id JOIN users u ON u.id = l.user_id "
        "WHERE s.gym_id = ? AND l.sent = 1 AND l.problem_id IS NOT NULL"
    )
    args: list = [gym_id]
    if since:
        q += " AND s.date >= ?"
        args.append(since)
    if until:
        q += " AND s.date <= ?"
        args.append(until)
    best: dict[tuple[int, int], sqlite3.Row] = {}
    for r in db.execute(q, args):
        k = (r["user_id"], r["problem_id"])
        if k not in best or r["attempts"] < best[k]["attempts"]:
            best[k] = r
    agg: dict[int, dict] = {}
    for (uid, _), r in best.items():
        a = agg.setdefault(uid, {"user": r["name"], "points": 0, "sends": 0, "hardest": -1, "flashes": 0})
        a["points"] += points(r["grade_v"], r["attempts"])
        a["sends"] += 1
        a["flashes"] += r["attempts"] == 1
        a["hardest"] = max(a["hardest"], r["grade_v"])
    ranked = sorted(agg.values(), key=lambda a: (-a["points"], -a["hardest"], a["user"].lower()))
    out, prev, rank = [], None, 0
    for i, a in enumerate(ranked, start=1):
        if a["points"] != prev:
            rank, prev = i, a["points"]
        out.append(
            {
                "rank": rank,
                "user": a["user"],
                "points": a["points"],
                "sends": a["sends"],
                "flashes": a["flashes"],
                "hardest": format_grade(a["hardest"]),
            }
        )
    return out
