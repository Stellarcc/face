"""v3.0 迁移：给 `person` 表补双端对齐字段。

背景：本项目（桌面识别引擎）与 Web 管理端（FastAPI + Vue）原本各管一份名单 ——
      Web 端叫 `students`，字段是 student_no / name / gender / class_name /
      major / phone；桌面端叫 `person`，只有 student_no / name / dept。
      两份名单靠人工抄，谁新增一个学生，另一边就漏一个。

      补上同名同义的字段后，`tools/sync_from_web.py` 才能把名单原样搬过来，
      两端的「学号」才是同一把钥匙。

新增列（全部可空）：
    gender        男 / 女
    class_name    班级
    major         专业（dept 仍保留，语义是「院系」，两者不是一回事）
    phone         联系方式
    web_sync_at   最后一次从 Web 端同步的时间；NULL = 本地录入或本地文件导入

用法：
    python tools/migrate_add_bridge_fields.py

安全性：
    · **幂等** —— 列已存在时什么都不做（跑多少次都行）
    · **不删任何数据** —— 只 ADD COLUMN，旧记录新列为 NULL
    · 只改结构，不动照片、不动向量、不动考勤

迁移后：
    旧记录的 gender / class_name / major / phone 为 NULL，
    录入页、识别页、考勤链路**完全不受影响**（没人读这几列做判定）；
    想补齐就用 `tools/sync_from_web.py --update` 从 Web 端拉一次。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from repository import db as rdb  # noqa: E402


# 与 schema.sql 保持同步。顺序无所谓，SQLite ADD COLUMN 只追加到末尾。
BRIDGE_COLUMNS = [
    ("gender", "TEXT"),
    ("class_name", "TEXT"),
    ("major", "TEXT"),
    ("phone", "TEXT"),
    ("web_sync_at", "TEXT"),
]


# ================================================================
# 迁移核心（做成函数，便于自检脚本对临时库调用）
# ================================================================
def add_bridge_columns(conn) -> list[str]:
    """给 `person` 补双端对齐字段。

    Returns:
        本次真正新增的列名列表；空列表 = 全都已存在（幂等，什么都没做）。

    Raises:
        RuntimeError: person 表不存在（库没初始化）。
    """
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(person)")}
    if not cols:
        raise RuntimeError("person 表不存在 —— 请先跑 tools/init_db.py")

    added: list[str] = []
    for name, decl in BRIDGE_COLUMNS:
        if name in cols:
            continue
        conn.execute(f"ALTER TABLE person ADD COLUMN {name} {decl}")
        added.append(name)
    if added:
        conn.commit()
    return added


def coverage(conn) -> dict:
    """统计各新列的非空占比（迁移后看一眼「有多少人还没对齐」）。"""
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(person)")}
    total = int(conn.execute("SELECT COUNT(*) AS n FROM person").fetchone()["n"])
    out = {"total": total}
    for name, _ in BRIDGE_COLUMNS:
        if name not in cols:
            out[name] = None
            continue
        n = int(
            conn.execute(
                f"SELECT COUNT({name}) AS n FROM person"
            ).fetchone()["n"]
        )
        out[name] = n
    return out


# ================================================================
# 命令行
# ================================================================
def main() -> int:
    db_path = C.DB_PATH
    print("=== v3.0 迁移：person 补双端对齐字段 ===")
    print(f"数据库: {db_path}")
    if not db_path.exists():
        print("❌ 数据库不存在 —— 先跑 tools/init_db.py")
        return 1

    conn = rdb.connect(str(db_path))
    try:
        added = add_bridge_columns(conn)
        if added:
            print(f"✅ 已新增列：{', '.join(added)}（旧记录为 NULL）")
        else:
            print("ℹ️ 列已齐，无需迁移（幂等，未做任何改动）")

        c = coverage(conn)
        total = c["total"]
        print(f"\n现有 {total} 人，各列已填情况：")
        for name, filled in c.items():
            if name == "total":
                continue
            if filled is None:
                print(f"   {name:14s} 列不存在")
            else:
                pct = (filled / total * 100) if total else 0.0
                print(f"   {name:14s} {filled}/{total}（{pct:.0f}%）")

        if total and (c.get("class_name") or 0) < total:
            print("\n想补齐上面缺的字段（从 Web 管理端拉名单）：")
            print("  python tools/sync_from_web.py            # 先预览")
            print("  python tools/sync_from_web.py --yes --update")
    finally:
        rdb.close(conn)

    print("\n完成（未删除任何数据）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
