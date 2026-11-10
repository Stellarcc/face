"""repository.photo_repo —— face_photo 表的读写。

**存相对路径，不存绝对路径**（设计方案 5.5）。
理由：`face_data/` 随项目走，项目换个盘符/换个用户名，绝对路径全废；
相对路径始终相对 `face_data/photos/`，只有根目录变了才需要改一处。

本文件**只写数据库**，不负责把图写到磁盘 —— 落盘是 service 的事。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from core import config as C


def norm_rel_path(path) -> str | None:
    """把任意路径规整成「相对 photos 根」的字符串，用 `/` 分隔。

    已经是相对路径 → 原样规整；是绝对路径且在 photos 下 → 剥掉根；
    其余（绝对且在库外）→ 原样存，但只要按约定存就不会走到这条分支。
    """
    if path is None:
        return None
    p = Path(path)
    root = Path(C.PHOTOS_DIR).resolve()
    try:
        if p.is_absolute():
            return p.resolve().relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()
    return p.as_posix()


def abs_path(rel_path: str | None) -> Path | None:
    """相对路径 → 绝对路径（读图时用）。None 原样返回。"""
    if not rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return Path(C.PHOTOS_DIR) / p


def insert_photo(
    conn: sqlite3.Connection,
    person_id: int,
    raw_path=None,
    aligned_path=None,
    *,
    commit: bool = True,
) -> int:
    """记录一个人的一对照片（原图 + 对齐图），返回 id。"""
    cur = conn.execute(
        "INSERT INTO face_photo (person_id, raw_path, aligned_path) VALUES (?, ?, ?)",
        (int(person_id), norm_rel_path(raw_path), norm_rel_path(aligned_path)),
    )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def list_photos(conn: sqlite3.Connection, person_id: int) -> list:
    """取某人的全部照片记录（按 id 顺序）。"""
    return conn.execute(
        "SELECT * FROM face_photo WHERE person_id = ? ORDER BY id", (int(person_id),)
    ).fetchall()


def count(conn: sqlite3.Connection, person_id: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM face_photo WHERE person_id = ?", (int(person_id),)
    ).fetchone()
    return int(row["n"])


def latest_aligned(conn: sqlite3.Connection, person_id: int):
    """取某人最后一张对齐图（M4 展示用）。返回相对路径字符串或 None。"""
    row = conn.execute(
        "SELECT aligned_path FROM face_photo WHERE person_id = ? "
        "ORDER BY id DESC LIMIT 1",
        (int(person_id),),
    ).fetchone()
    return None if row is None else row["aligned_path"]


def delete_by_person(
    conn: sqlite3.Connection, person_id: int, *, commit: bool = True
) -> int:
    cur = conn.execute("DELETE FROM face_photo WHERE person_id = ?", (int(person_id),))
    if commit:
        conn.commit()
    return cur.rowcount


def delete_by_id(
    conn: sqlite3.Connection, photo_id: int, *, commit: bool = True
) -> int:
    """按 id 删一条照片记录（v2.4：录入「放弃」时回滚本次新增要用）。"""
    cur = conn.execute("DELETE FROM face_photo WHERE id = ?", (int(photo_id),))
    if commit:
        conn.commit()
    return cur.rowcount
