"""repository.attendance_repo —— attendance 表的读写。

M3 只用到 `session_key` 相关的最小能力（本文件先建好，供 M4 直接复用）。

关键约束：`UNIQUE(person_id, session_key)`。
同一节课同一人只记一次 —— 靠数据库唯一索引兜底，而不是靠应用层查一遍再插
（查-插之间有竞态窗口，而且多端共享一个库时必然踩到）。
所以写入统一用 `INSERT ... ON CONFLICT DO NOTHING`，让数据库替我们判重。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def mark(
    conn: sqlite3.Connection,
    person_id: int,
    session_key: str,
    *,
    method: str = "face",
    similarity: float | None = None,
    runner_up_sim: float | None = None,
    sharpness: float | None = None,
    brightness: float | None = None,
    ts: str | None = None,
    commit: bool = True,
) -> tuple[int, bool]:
    """记一次出勤。返回 (attendance_id, 是否新插入)。

    重复（同人同 session）→ 返回已存在那行的 id 且 inserted=False。
    """
    ts = ts or _now()
    cur = conn.execute(
        "INSERT INTO attendance "
        "(person_id, ts, session_key, method, similarity, runner_up_sim, sharpness, brightness) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(person_id, session_key) DO NOTHING",
        (
            int(person_id),
            ts,
            session_key,
            method,
            _f(similarity),
            _f(runner_up_sim),
            _f(sharpness),
            _f(brightness),
        ),
    )
    inserted = cur.rowcount > 0
    if commit:
        conn.commit()
    if inserted:
        return int(cur.lastrowid), True

    row = conn.execute(
        "SELECT id FROM attendance WHERE person_id = ? AND session_key = ?",
        (int(person_id), session_key),
    ).fetchone()
    return (int(row["id"]) if row else -1), False


def _f(v):
    return None if v is None else float(v)


def has_marked(conn: sqlite3.Connection, person_id: int, session_key: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM attendance WHERE person_id = ? AND session_key = ? LIMIT 1",
        (int(person_id), session_key),
    ).fetchone()
    return row is not None


def list_session(conn: sqlite3.Connection, session_key: str) -> list:
    """某节课的全部出勤记录，带上姓名/学号（按时间排序）。"""
    return conn.execute(
        "SELECT a.*, p.name AS name, p.student_no AS student_no "
        "FROM attendance a JOIN person p ON p.id = a.person_id "
        "WHERE a.session_key = ? ORDER BY a.ts, a.id",
        (session_key,),
    ).fetchall()


def count_session(conn: sqlite3.Connection, session_key: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM attendance WHERE session_key = ?", (session_key,)
    ).fetchone()
    return int(row["n"])


def count_by_person(conn: sqlite3.Connection, person_id: int) -> int:
    """某人累计有多少条打卡记录（删除确认弹窗要写清影响面）。"""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM attendance WHERE person_id = ?", (int(person_id),)
    ).fetchone()
    return int(row["n"])


def list_recent(conn: sqlite3.Connection, limit: int = 20) -> list:
    return conn.execute(
        "SELECT a.*, p.name AS name, p.student_no AS student_no "
        "FROM attendance a JOIN person p ON p.id = a.person_id "
        "ORDER BY a.ts DESC, a.id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()


def delete_session(conn: sqlite3.Connection, session_key: str, *, commit: bool = True) -> int:
    cur = conn.execute("DELETE FROM attendance WHERE session_key = ?", (session_key,))
    if commit:
        conn.commit()
    return cur.rowcount


def delete_by_person(
    conn: sqlite3.Connection, person_id: int, *, commit: bool = True
) -> int:
    cur = conn.execute("DELETE FROM attendance WHERE person_id = ?", (int(person_id),))
    if commit:
        conn.commit()
    return cur.rowcount
