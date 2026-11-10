"""repository.db —— SQLite 连接管理。

**本文件最重要的约定**：PRAGMA 是「连接级」的，不是「数据库级」的。
`foreign_keys` 尤其如此 —— 它在 SQLite 里默认关闭，而且**每个新连接都必须重设**，
否则 `ON DELETE CASCADE` 静默失效：删 person 时 face_feature 不跟着删，
库会慢慢攒出一堆孤儿特征，直到某天 M4 匹配时冒出"幽灵样本"。

所以 connect() 是唯一建连接的正道，不要在别处写 `sqlite3.connect(...)`。

另：`journal_mode=WAL` 是少数「写进数据库文件、跨连接保留」的 PRAGMA，
但为了幂等和可读性，仍然每次一起执行，代价可忽略。
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

# 允许 `python repository/db.py` 直接跑（否则找不到 core 包）
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "tools" / "schema.sql"

# 建表语句随包一起读，只读一次
_SCHEMA_CACHE: str | None = None


def _schema_sql() -> str:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        _SCHEMA_CACHE = SCHEMA_PATH.read_text(encoding="utf-8")
    return _SCHEMA_CACHE


def connect(db_path=None, *, ensure_schema: bool = True) -> sqlite3.Connection:
    """建一个「配置正确」的连接。所有 repository 函数都吃这个连接。

    Args:
        db_path: 库文件路径；None → `C.DB_PATH`；":memory:" → 内存库（测试用）。
        ensure_schema: 是否顺带把 schema.sql 跑一遍（幂等，CREATE IF NOT EXISTS）。

    Returns:
        sqlite3.Connection，`row_factory = sqlite3.Row`（可用列名取值）。
    """
    path = C.DB_PATH if db_path is None else db_path

    if path == ":memory:":
        conn = sqlite3.connect(":memory:")
    else:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：M3/M4 里 service 可能在工作线程里碰库；
        # 我们的写入都是短事务、且由 service 串行发起，所以不额外加锁。
        conn = sqlite3.connect(str(p), check_same_thread=False)

    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    if ensure_schema:
        conn.executescript(_schema_sql())
    return conn


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    """把 `C.DB.PRAGMAS` 逐条执行。**每个新连接都必须调一次。**"""
    for stmt in C.DB.PRAGMAS:
        try:
            conn.execute(stmt)
        except sqlite3.DatabaseError as exc:
            # WAL 在内存库上会失败，不影响其它 PRAGMA
            if C.DEBUG:
                print(f"[db] PRAGMA 跳过 {stmt!r}: {exc}")
    # 与 C.DB.PRAGMAS 里字符串大小写无关地做一次兜底（防御式）
    conn.execute("PRAGMA foreign_keys=ON")


@contextmanager
def transaction(conn: sqlite3.Connection):
    """事务上下文：正常提交，异常回滚。

    用法：
        with transaction(conn):
            person_repo.create_person(...)
            feature_repo.insert_feature(...)   # 失败则两条一起回滚
    """
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def close(conn: sqlite3.Connection | None) -> None:
    """安静地关闭连接（None / 已关都不报错）。"""
    if conn is None:
        return
    try:
        conn.close()
    except Exception:
        pass


def table_names(conn: sqlite3.Connection) -> list[str]:
    """列出用户表（测试与诊断用）。"""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def journal_mode(conn: sqlite3.Connection) -> str:
    """当前 journal_mode（测试用；WAL 时返回 'wal'）。"""
    return str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()


def foreign_keys_on(conn: sqlite3.Connection) -> bool:
    """当前连接的 foreign_keys 开关（测试用）。"""
    return bool(conn.execute("PRAGMA foreign_keys").fetchone()[0])


if __name__ == "__main__":
    c = connect()
    print("库文件:", C.DB_PATH)
    print("表:", table_names(c))
    print("journal_mode:", journal_mode(c))
    print("foreign_keys:", foreign_keys_on(c))
    close(c)
