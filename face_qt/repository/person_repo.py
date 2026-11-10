"""repository.person_repo —— person 表的读写。

只做 SQL。不做去重、不生成路径、不管照片。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def exists(conn: sqlite3.Connection, student_no: str) -> bool:
    """学号是否已存在（A3-18 重复学号拒绝用）。"""
    row = conn.execute(
        "SELECT 1 FROM person WHERE student_no = ? LIMIT 1", (student_no,)
    ).fetchone()
    return row is not None


def get_by_student_no(conn: sqlite3.Connection, student_no: str):
    """按学号取人，返回 sqlite3.Row 或 None。"""
    return conn.execute(
        "SELECT * FROM person WHERE student_no = ?", (student_no,)
    ).fetchone()


def get_by_id(conn: sqlite3.Connection, person_id: int):
    return conn.execute(
        "SELECT * FROM person WHERE id = ?", (person_id,)
    ).fetchone()


def create_person(
    conn: sqlite3.Connection,
    student_no: str,
    name: str,
    dept: str | None = None,
    *,
    face_status: str = "active",
    gender: str | None = None,
    class_name: str | None = None,
    major: str | None = None,
    phone: str | None = None,
    web_sync_at: str | None = None,
    commit: bool = True,
) -> int:
    """插入一个人，返回自增 id。

    v3.0 起支持一批「双端对齐字段」（gender / class_name / major / phone /
    web_sync_at），全部可选、默认 NULL —— 老调用方一个字都不用改。

    Raises:
        ValueError: student_no / name 为空。
        sqlite3.IntegrityError: 学号重复（UNIQUE 约束）。
    """
    student_no = (student_no or "").strip()
    name = (name or "").strip()
    if not student_no:
        raise ValueError("学号不能为空")
    if not name:
        raise ValueError("姓名不能为空")

    cur = conn.execute(
        "INSERT INTO person (student_no, name, dept, face_status, created_at, "
        "                    gender, class_name, major, phone, web_sync_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (student_no, name, (dept or "").strip() or None, face_status, _now(),
         _blank(gender), _blank(class_name), _blank(major), _blank(phone),
         _blank(web_sync_at)),
    )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def _blank(v) -> str | None:
    """空串归一成 NULL —— 库里「没有」只有一种写法。"""
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def get_or_create(
    conn: sqlite3.Connection,
    student_no: str,
    name: str,
    dept: str | None = None,
    *,
    commit: bool = True,
) -> tuple[int, bool]:
    """取人；不存在则建。返回 (person_id, created)。

    用于「采集即入库」：第 1 帧落库时建 person，后续帧复用。
    """
    row = get_by_student_no(conn, student_no)
    if row is not None:
        return int(row["id"]), False
    pid = create_person(conn, student_no, name, dept, commit=commit)
    return pid, True


def set_face_status(
    conn: sqlite3.Connection,
    student_no: str,
    status: str,
    *,
    commit: bool = True,
) -> int:
    """更新人脸状态（active / disabled）。返回受影响行数。"""
    cur = conn.execute(
        "UPDATE person SET face_status = ? WHERE student_no = ?",
        (status, student_no),
    )
    if commit:
        conn.commit()
    return cur.rowcount


def list_all(conn: sqlite3.Connection, *, only_active: bool = False) -> list:
    """列出所有人（M4 建 gallery 用；按 id 稳定排序）。"""
    sql = "SELECT * FROM person"
    if only_active:
        sql += " WHERE face_status = 'active'"
    sql += " ORDER BY id"
    return conn.execute(sql).fetchall()


def update_info(
    conn: sqlite3.Connection,
    student_no: str,
    *,
    name: str | None = None,
    dept: str | None = None,
    commit: bool = True,
) -> int:
    """改姓名/院系（None 表示不改）。"""
    sets, args = [], []
    if name is not None:
        sets.append("name = ?")
        args.append(name.strip())
    if dept is not None:
        sets.append("dept = ?")
        args.append((dept or "").strip() or None)
    if not sets:
        return 0
    args.append(student_no)
    cur = conn.execute(f"UPDATE person SET {', '.join(sets)} WHERE student_no = ?", args)
    if commit:
        conn.commit()
    return cur.rowcount


def update_profile(
    conn: sqlite3.Connection,
    student_no: str,
    *,
    name: str | None = None,
    gender: str | None = None,
    class_name: str | None = None,
    major: str | None = None,
    phone: str | None = None,
    web_sync_at: str | None = None,
    commit: bool = True,
) -> int:
    """改双端对齐字段（v3.0，`tools/sync_from_web.py --update` 用）。

    ★ 语义：**None = 不改**，不是「清空」。

      这样做是为了防一种真实事故：Web 端如果是老版本的库，`students` 表
      可能压根没有 `gender` / `phone` 列，读出来就是 None。若把 None 当成
      「清空」，一次同步就会把本地攒了半年的联系方式全抹掉。

      代价是 Web 端主动清空某个字段时，本地不会跟着清 —— 名单同步本就不是
      双向镜像，可以接受。

    ★ 本函数**不碰** `face_status` / `dept`：前者是本地「录没录脸」的权威
      状态，后者是院系（Web 端没有这个字段，拿专业覆盖是错的）。
    """
    sets, args = [], []
    for col, val in (("name", name), ("gender", gender), ("class_name", class_name),
                     ("major", major), ("phone", phone), ("web_sync_at", web_sync_at)):
        if val is None:
            continue
        sets.append(f"{col} = ?")
        args.append(_blank(val))
    if not sets:
        return 0
    args.append(student_no)
    cur = conn.execute(f"UPDATE person SET {', '.join(sets)} WHERE student_no = ?", args)
    if commit:
        conn.commit()
    return cur.rowcount


def delete_person(
    conn: sqlite3.Connection, student_no: str, *, commit: bool = True
) -> int:
    """删人。依赖 `foreign_keys=ON` 让 face_feature / face_photo / attendance 级联删除。"""
    cur = conn.execute("DELETE FROM person WHERE student_no = ?", (student_no,))
    if commit:
        conn.commit()
    return cur.rowcount
