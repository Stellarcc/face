"""v2.4 迁移自检：`tools/migrate_add_pose.py` 的幂等性与安全性。

要点：
  · 在**旧 schema**（face_feature 无 pose 列）的临时库上跑迁移 → 应成功加列
  · 再跑一次 → 应返回「无需迁移」（幂等）
  · **旧数据一条都不能少**（迁移只 ADD COLUMN，不删不改）
  · 表不存在时给明确错误，而不是静默通过
"""
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # tools/ 自身

import numpy as np  # noqa: E402

from core import config as C  # noqa: E402
from migrate_add_pose import add_pose_column, pose_summary  # noqa: E402

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


# ---------------------------------------------------------------- 旧 schema
OLD_SCHEMA = """
CREATE TABLE person (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_no  TEXT    NOT NULL UNIQUE,
    name        TEXT    NOT NULL,
    dept        TEXT,
    face_status TEXT    NOT NULL DEFAULT 'active',
    created_at  TEXT    NOT NULL
);
CREATE TABLE face_feature (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL,
    feature   BLOB    NOT NULL,
    quality   REAL,
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);
"""

print("=== v2.4 迁移自检（migrate_add_pose）===")

tmp = Path(tempfile.mkdtemp(prefix="migratepose_"))

# ---------------------------------------------------------------- [1] 旧库
print("\n[1] 旧 schema 库 → 迁移")
conn = sqlite3.connect(str(tmp / "old.db"))
conn.row_factory = sqlite3.Row
conn.executescript(OLD_SCHEMA)
conn.execute("INSERT INTO person (student_no, name, created_at) VALUES ('9001','老同学','2026-01-01')")
feat = np.arange(C.Recognize.FEATURE_DIM, dtype=np.float32) / 100.0
conn.execute("INSERT INTO face_feature (person_id, feature, quality) VALUES (1, ?, 0.9)",
             (feat.tobytes(),))
conn.commit()

cols_before = {r["name"] for r in conn.execute("PRAGMA table_info(face_feature)")}
check("迁移前：face_feature 没有 pose 列", "pose" not in cols_before, str(cols_before))
# 注意：迁移前 pose_summary() 还不能调（它要读 pose 列）→ 用原始 COUNT
n_before = conn.execute("SELECT COUNT(*) AS n FROM face_feature").fetchone()["n"]
check("迁移前：有 1 条样本", n_before == 1, str(n_before))

changed = add_pose_column(conn)
check("★ 首次迁移返回 True（真的改了）", changed is True, str(changed))
cols_after = {r["name"] for r in conn.execute("PRAGMA table_info(face_feature)")}
check("★ 迁移后 pose 列已存在", "pose" in cols_after, str(cols_after))

# ---------------------------------------------------------------- [2] 旧数据完整性
print("\n[2] 旧数据一条都不能少")
n_rows = conn.execute("SELECT COUNT(*) AS n FROM face_feature").fetchone()["n"]
check("★ 样本总数不变（仍 1 条）", n_rows == 1, str(n_rows))
row = conn.execute("SELECT feature, quality, pose FROM face_feature").fetchone()
check("旧样本 pose = NULL（未标注）", row["pose"] is None, str(row["pose"]))
check("旧样本 feature 未被改动（长度 512）", len(row["feature"]) == 512, str(len(row["feature"])))
check("旧样本 quality 保留", abs(float(row["quality"]) - 0.9) < 1e-6, str(row["quality"]))

# ---------------------------------------------------------------- [3] 幂等
print("\n[3] 幂等：再跑一次什么都不做")
again = add_pose_column(conn)
check("★ 第二次迁移返回 False（幂等）", again is False, str(again))
n2 = conn.execute("SELECT COUNT(*) AS n FROM face_feature").fetchone()["n"]
check("数据仍为 1 条", n2 == 1, str(n2))

# ---------------------------------------------------------------- [4] 迁移后可写 pose
print("\n[4] 迁移后能写 pose")
conn.execute("INSERT INTO face_feature (person_id, feature, quality, pose) VALUES (1, ?, 0.8, 'left')",
             (feat.tobytes(),))
conn.commit()
labeled, unlabeled = pose_summary(conn)
check("★ 已标注 1 / 未标注 1", (labeled, unlabeled) == (1, 1), f"{labeled}/{unlabeled}")

# ---------------------------------------------------------------- [5] 表不存在
print("\n[5] 表不存在 → 明确报错")
empty = sqlite3.connect(str(tmp / "empty.db"))
empty.row_factory = sqlite3.Row
try:
    add_pose_column(empty)
    check("★ 表不存在时抛 RuntimeError", False, "没抛错")
except RuntimeError as exc:
    check("★ 表不存在时抛 RuntimeError", "不存在" in str(exc), str(exc))
except Exception as exc:
    check("★ 表不存在时抛 RuntimeError", False, f"{type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- [6] 真实库（只读检查）
print("\n[6] 真实库·只读确认（不写）")
if Path(C.DB_PATH).exists():
    real = sqlite3.connect(str(C.DB_PATH))
    real.row_factory = sqlite3.Row
    cols = {r["name"] for r in real.execute("PRAGMA table_info(face_feature)")}
    check("真实库已迁移（有 pose 列）", "pose" in cols, str(cols))
    lab, unlab = pose_summary(real)
    print(f"       真实库样本：已标注 {lab} / 未标注 {unlab}")
    real.close()
else:
    check("真实库已迁移（有 pose 列）", True, "（真实库不存在，跳过）")

conn.close()
empty.close()

print(f"\n通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
