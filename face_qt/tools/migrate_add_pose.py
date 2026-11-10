"""v2.4 迁移：给 `face_feature` 表补 `pose` 列。

背景：录入页改版（正脸 3 + 左 1 + 右 1 配额）需要记录"这一张是哪个姿态"，
      而 v2.4 之前的 `face_feature` 只有 (person_id, feature, quality)。

用法：
    python tools/migrate_add_pose.py

安全性：
    · **幂等** —— 列已存在时什么都不做（跑多少次都行）
    · **不删任何数据** —— 只 ADD COLUMN，旧样本的 pose 为 NULL（显示"旧版/未标注"）
    · 只改数据库结构，不动照片文件

迁移后：
    旧样本 pose=NULL，识别链路**完全不受影响**（matcher 根本不读 pose）；
    只是录入页无法把它们归入某个姿态槽位 —— 想按新规则重采时用「重新采集」。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from repository import db as rdb  # noqa: E402


# ================================================================
# 迁移核心（做成函数，便于自检脚本对临时库调用）
# ================================================================
def add_pose_column(conn) -> bool:
    """给 `face_feature` 补 `pose TEXT` 列。

    Returns:
        True  = 本次真的加了列
        False = 列已存在（幂等，什么都没做）

    Raises:
        RuntimeError: 表不存在（库没初始化）。
    """
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(face_feature)")}
    if not cols:
        raise RuntimeError("face_feature 表不存在 —— 请先跑 tools/init_db.py")
    if "pose" in cols:
        return False
    conn.execute("ALTER TABLE face_feature ADD COLUMN pose TEXT")
    conn.commit()
    return True


def pose_summary(conn) -> tuple[int, int]:
    """返回 (已标注条数, 未标注条数)。"""
    row = conn.execute(
        "SELECT COUNT(pose) AS labeled, COUNT(*) - COUNT(pose) AS unlabeled "
        "FROM face_feature"
    ).fetchone()
    return int(row["labeled"]), int(row["unlabeled"])


# ================================================================
# 命令行
# ================================================================
def main() -> int:
    db_path = C.DB_PATH
    print("=== v2.4 迁移：face_feature 补 pose 列 ===")
    print(f"数据库: {db_path}")
    if not db_path.exists():
        print("❌ 数据库不存在 —— 先跑 tools/init_db.py")
        return 1

    conn = rdb.connect(str(db_path))
    try:
        changed = add_pose_column(conn)
        if changed:
            print("✅ 已新增列 face_feature.pose（旧样本为 NULL = 未标注）")
        else:
            print("ℹ️ 列 pose 已存在，无需迁移（幂等，未做任何改动）")

        labeled, unlabeled = pose_summary(conn)
        print(f"现有样本：共 {labeled + unlabeled} 条"
              f"（已标注 {labeled} / 未标注 {unlabeled}）")
        if unlabeled:
            print("   ⚠️ 未标注的是 v2.4 之前的旧样本：识别照常用，"
                  "但不会计入姿态配额；如需按新规则采集请到录入页点「重新采集」。")
    finally:
        rdb.close(conn)

    print("完成（未删除任何数据）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
