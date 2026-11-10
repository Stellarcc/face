"""repository.feature_repo —— face_feature 表的读写 + BLOB 序列化。

**序列化约定（A3-4 的命门）**：特征一律以 `float32` 存、以 `float32` 读。
写入时 `astype(np.float32).tobytes()`，读出时 `np.frombuffer(blob, dtype=np.float32)`。
两端 dtype 必须严格一致 —— 只要有一边写成 float64，特征就变成 256 个 float32
的乱码（长度翻倍、后半段全是垃圾），而 SQLite 不会报任何错。

注意 `np.frombuffer` 返回的是**只读视图**（直接指向 blob 内存）。
库里取出来的 blob 是 Python bytes（不可变），后面 M4 要按 `gallery @ query`
做矩阵乘，需要可写连续内存 → 统一用 `.copy()` 转成独立数组，
顺便规避「bytes 被 GC 后视图悬空」的隐患。
"""

from __future__ import annotations

import sqlite3

import numpy as np

from core import config as C


# ---------------------------------------------------------------- 序列化

def feature_to_blob(feature) -> bytes:
    """numpy 向量 → BLOB。强制 float32、展平、C 连续。"""
    arr = np.asarray(feature, dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(arr).tobytes()


def blob_to_feature(blob: bytes) -> np.ndarray:
    """BLOB → numpy float32 向量（独立可写副本）。"""
    return np.frombuffer(blob, dtype=np.float32).copy()


# ---------------------------------------------------------------- 写

def insert_feature(
    conn: sqlite3.Connection,
    person_id: int,
    feature,
    quality: float | None = None,
    pose: str | None = None,
    *,
    commit: bool = True,
) -> int:
    """存一条人脸特征，返回 face_feature.id。

    Args:
        pose: 采集姿态桶 'front' / 'left' / 'right'；
              None 表示未标注（v2.4 之前的旧数据，或调用方不关心姿态）。

    Raises:
        ValueError: 特征维度不是 128。
    """
    arr = np.asarray(feature, dtype=np.float32).reshape(-1)
    if arr.shape[0] != C.Recognize.FEATURE_DIM:
        raise ValueError(
            f"特征维度应为 {C.Recognize.FEATURE_DIM}，实际 {arr.shape[0]}"
        )
    cur = conn.execute(
        "INSERT INTO face_feature (person_id, feature, quality, pose) "
        "VALUES (?, ?, ?, ?)",
        (int(person_id), feature_to_blob(arr),
         None if quality is None else float(quality),
         None if pose is None else str(pose)),
    )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def insert_many(
    conn: sqlite3.Connection,
    person_id: int,
    features,
    qualities=None,
    *,
    commit: bool = True,
) -> list[int]:
    """批量存。features 为可迭代的 128 维向量。"""
    ids = []
    for i, feat in enumerate(features):
        q = None if qualities is None else qualities[i]
        ids.append(insert_feature(conn, person_id, feat, q, commit=False))
    if commit:
        conn.commit()
    return ids


# ---------------------------------------------------------------- 读

def list_features(conn: sqlite3.Connection, person_id: int) -> list[np.ndarray]:
    """取某人的全部特征（按 id 顺序）。"""
    rows = conn.execute(
        "SELECT feature FROM face_feature WHERE person_id = ? ORDER BY id",
        (int(person_id),),
    ).fetchall()
    return [blob_to_feature(r["feature"]) for r in rows]


def list_rows(conn: sqlite3.Connection, person_id: int) -> list:
    """取某人的全部行（含 id / quality），测试与诊断用。"""
    return conn.execute(
        "SELECT * FROM face_feature WHERE person_id = ? ORDER BY id",
        (int(person_id),),
    ).fetchall()


def count(conn: sqlite3.Connection, person_id: int) -> int:
    """某人已有多少张样本（配额检查：上限 C.Recognize.MAX_SAMPLES）。"""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM face_feature WHERE person_id = ?", (int(person_id),)
    ).fetchone()
    return int(row["n"])


def count_all(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) AS n FROM face_feature").fetchone()["n"])


def pose_counts(conn: sqlite3.Connection, person_id: int) -> dict[str, int]:
    """某人各姿态桶的样本数（v2.4）。

    返回固定含三个键，缺的补 0：
        {"front": n, "left": n, "right": n, "unlabeled": n}
    `unlabeled` = pose 为 NULL 的旧样本（v2.4 之前采集，无法归类）。
    """
    out = {"front": 0, "left": 0, "right": 0, "unlabeled": 0}
    rows = conn.execute(
        "SELECT pose, COUNT(*) AS n FROM face_feature WHERE person_id = ? "
        "GROUP BY pose",
        (int(person_id),),
    ).fetchall()
    for r in rows:
        p = None if r["pose"] is None else str(r["pose"])
        if p in ("front", "left", "right"):
            out[p] = int(r["n"])
        else:
            out["unlabeled"] += int(r["n"])
    return out


def load_gallery(conn: sqlite3.Connection):
    """加载全部可用于比对的 (person_id, name, student_no, feature)。

    M4 用。M3 暂不调用，但放在这里让特征读写集中一处。

    返回 `(features: np.ndarray[M,128], meta: list[dict])`。
    空库时 features 形状为 (0, 128)，避免调用方还要判空。
    """
    rows = conn.execute(
        "SELECT f.person_id AS pid, p.name AS name, p.student_no AS sno, f.feature AS feat "
        "FROM face_feature f JOIN person p ON p.id = f.person_id "
        "WHERE p.face_status = 'active' ORDER BY f.person_id, f.id"
    ).fetchall()
    if not rows:
        return np.zeros((0, C.Recognize.FEATURE_DIM), dtype=np.float32), []
    feats = np.stack([blob_to_feature(r["feat"]) for r in rows]).astype(np.float32)
    meta = [
        {"person_id": int(r["pid"]), "name": r["name"], "student_no": r["sno"]}
        for r in rows
    ]
    return feats, meta


def delete_by_person(
    conn: sqlite3.Connection, person_id: int, *, commit: bool = True
) -> int:
    cur = conn.execute("DELETE FROM face_feature WHERE person_id = ?", (int(person_id),))
    if commit:
        conn.commit()
    return cur.rowcount


def delete_feature(
    conn: sqlite3.Connection, feature_id: int, *, commit: bool = True
) -> int:
    cur = conn.execute("DELETE FROM face_feature WHERE id = ?", (int(feature_id),))
    if commit:
        conn.commit()
    return cur.rowcount
