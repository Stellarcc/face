"""建立数据库 —— 执行 schema.sql 并设置 PRAGMA。

用法：python tools/init_db.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C


def init_db(db_path: Path = None) -> sqlite3.Connection:
    db_path = Path(db_path or C.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    schema = Path(__file__).parent / "schema.sql"
    sql = schema.read_text(encoding="utf-8")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    for pragma in C.DB.PRAGMAS:
        conn.execute(pragma)
    conn.executescript(sql)
    conn.commit()
    return conn


def verify(conn: sqlite3.Connection) -> bool:
    ok = True

    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [r[0] for r in cur.fetchall()]
    expected = {"person", "face_feature", "face_photo", "attendance"}
    print(f"  表: {tables}")
    missing = expected - set(tables)
    if missing:
        print(f"  ❌ 缺表: {missing}")
        ok = False
    else:
        print("  ✅ 4 张表齐全")

    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    print(f"  journal_mode = {mode}  {'' if mode.lower()=='wal' else '❌ 应为 wal'}")
    if mode.lower() != "wal":
        ok = False

    fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    print(f"  foreign_keys = {fk}  {'' if fk==1 else '（注意：每个新连接都要重设）'}")

    idx = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%';")]
    print(f"  索引: {idx}")
    return ok


def main() -> int:
    print("=" * 60)
    print("建立数据库")
    print("=" * 60)
    print(f"路径: {C.DB_PATH}")
    conn = init_db()
    ok = verify(conn)
    conn.close()
    print("=" * 60)
    print("✅ 完成" if ok else "❌ 有问题，请检查")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
