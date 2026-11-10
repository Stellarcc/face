"""v3.0 自检：双端桥接（schema 迁移 + 名单同步 + 考勤导出）。

要点：
  · 迁移脚本幂等，且旧数据一条不少、旧列一个不改
  · 名单同步：新增 / 跳过 / 更新三档语义正确
  · **绝不覆盖 face_status**（本地「录没录脸」是权威状态）
  · **绝不覆盖 dept**（Web 端没有院系字段，拿专业覆盖是错的）
  · 老版本 Web 库缺 gender / phone 列时不崩，且不会把本地资料清空
  · 同步幂等：连跑两次结果一致
  · 考勤导出的字段完整、gap = similarity − runner_up_sim
"""
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # tools/ 自身

from migrate_add_bridge_fields import add_bridge_columns, coverage  # noqa: E402
from service import bridge_service as B  # noqa: E402

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


# ---------------------------------------------------------------- 旧 schema（v3.0 之前）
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
    pose      TEXT,
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);
CREATE TABLE attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id     INTEGER NOT NULL,
    ts            TEXT    NOT NULL,
    session_key   TEXT    NOT NULL,
    method        TEXT    NOT NULL DEFAULT 'face',
    similarity    REAL,
    runner_up_sim REAL,
    sharpness     REAL,
    brightness    REAL,
    FOREIGN KEY (person_id) REFERENCES person(id) ON DELETE CASCADE
);
"""

# 模拟 Web 管理端的 students 表（字段与 text9.18/data/schema.sql 一致）
WEB_SCHEMA = """
CREATE TABLE students (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_no  VARCHAR(20) NOT NULL UNIQUE,
    name        VARCHAR(50) NOT NULL,
    gender      VARCHAR(10),
    class_name  VARCHAR(50),
    major       VARCHAR(50),
    age         INTEGER,
    phone       VARCHAR(20),
    face_status INTEGER NOT NULL DEFAULT 0,
    created_at  DATETIME,
    updated_at  DATETIME
);
"""


def make_web_db(path, rows, *, schema=WEB_SCHEMA, cols=None):
    """造一个 Web 端库。cols 不为 None 时按给定列建表（模拟老版本库缺列）。"""
    conn = sqlite3.connect(str(path))
    if cols is None:
        conn.executescript(schema)
        conn.executemany(
            "INSERT INTO students (student_no,name,gender,class_name,major,phone,face_status)"
            " VALUES (?,?,?,?,?,?,?)",
            rows,
        )
    else:
        body = ", ".join(f"{c} TEXT" for c in cols if c != "face_status")
        conn.executescript(
            f"CREATE TABLE students ({body}, face_status INTEGER DEFAULT 0);"
        )
        placeholders = ",".join("?" * len(cols))
        conn.executemany(f"INSERT INTO students VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


print("=== v3.0 自检（双端桥接 bridge）===")

tmp = Path(tempfile.mkdtemp(prefix="bridge_"))

# ================================================================
print("\n[1] 迁移：旧 schema → 补 5 列")
# ================================================================
conn = sqlite3.connect(str(tmp / "old.db"))
conn.row_factory = sqlite3.Row
conn.executescript(OLD_SCHEMA)
conn.execute("INSERT INTO person (student_no,name,dept,face_status,created_at)"
             " VALUES ('S001','张三','信息学院','active','2026-10-01 09:00:00')")
conn.commit()

before_cols = [r["name"] for r in conn.execute("PRAGMA table_info(person)")]
added = add_bridge_columns(conn)
check("首次迁移返回新增列", set(added) == {"gender", "class_name", "major", "phone", "web_sync_at"},
      f"实际 {added}")

again = add_bridge_columns(conn)
check("再次迁移幂等（无新增）", again == [], f"实际 {again}")

after_cols = [r["name"] for r in conn.execute("PRAGMA table_info(person)")]
check("旧列一个不少、且顺序不变", after_cols[:len(before_cols)] == before_cols,
      f"{before_cols} vs {after_cols}")

row = conn.execute("SELECT * FROM person WHERE student_no='S001'").fetchone()
check("旧数据原样保留", row["name"] == "张三" and row["dept"] == "信息学院"
      and row["face_status"] == "active")
check("旧记录新列为 NULL", row["gender"] is None and row["class_name"] is None)

cov = coverage(conn)
check("coverage 统计正确", cov["total"] == 1 and cov["class_name"] == 0, f"{cov}")

conn.execute("DELETE FROM person")
conn.commit()

# 缺表时报明确错误
empty = sqlite3.connect(":memory:")
empty.row_factory = sqlite3.Row
try:
    add_bridge_columns(empty)
    check("无 person 表 → 抛 RuntimeError", False)
except RuntimeError:
    check("无 person 表 → 抛 RuntimeError", True)
empty.close()

# ================================================================
print("\n[2] 读 Web 端名单")
# ================================================================
web = tmp / "web.db"
make_web_db(web, [
    ("202301001", "李小伟", "男", "计科2301", "计算机科学与技术", "13800000001", 0),
    ("202311619", "张明", "男", "计科2301", "计算机科学与技术", "111222333", 1),
    ("202411632", "刘海洋", "男", "人工智能2401", "人工智能", "", 0),
])

students = B.read_web_students(web)
check("读到 3 人", len(students) == 3, f"实际 {len(students)}")
check("按学号升序", [s.student_no for s in students] ==
      ["202301001", "202311619", "202411632"])
check("字段映射正确", students[1].name == "张明" and students[1].class_name == "计科2301"
      and students[1].major == "计算机科学与技术" and students[1].phone == "111222333")
check("空字符串归一成 None", students[2].phone is None, f"实际 {students[2].phone!r}")

try:
    B.read_web_students(tmp / "nope.db")
    check("库不存在 → BridgeError", False)
except B.BridgeError:
    check("库不存在 → BridgeError", True)

bad = tmp / "bad.db"
sqlite3.connect(str(bad)).close()
try:
    B.read_web_students(bad)
    check("无 students 表 → BridgeError", False)
except B.BridgeError:
    check("无 students 表 → BridgeError", True)

# 老版本 Web 库：缺 gender / phone 列
old_web = tmp / "old_web.db"
make_web_db(old_web, [
    ("202301001", "李小伟", 0),
    ("202311700", "新同学", 0),
], cols=["student_no", "name", "face_status"])
legacy = B.read_web_students(old_web)
check("老库缺列也能读（不崩）", len(legacy) == 2)
check("缺列字段为 None", legacy[0].gender is None and legacy[0].phone is None)

# ================================================================
print("\n[3] 名单同步：skip 模式")
# ================================================================
conn = sqlite3.connect(str(tmp / "local.db"))
conn.row_factory = sqlite3.Row
conn.executescript(OLD_SCHEMA)
add_bridge_columns(conn)
# 本地已有一个人，且录过脸、有院系
conn.execute("INSERT INTO person (student_no,name,dept,face_status,created_at)"
             " VALUES ('202311619','旧名字','数据科学与人工智能','active','2026-10-01')")
conn.execute("INSERT INTO face_feature (person_id,feature,quality) VALUES (1,?,0.9)", (b"x",))
conn.commit()
pid_before = conn.execute("SELECT id FROM person WHERE student_no='202311619'").fetchone()["id"]

rep = B.sync_roster(conn, students, mode=B.MODE_SKIP, dry_run=True)
check("dry_run 报告将新增 2", rep.added == 2 and rep.updated == 0, rep.summary())
n = conn.execute("SELECT COUNT(*) AS n FROM person").fetchone()["n"]
check("dry_run 真的没写库", n == 1, f"实际 {n}")

rep = B.sync_roster(conn, students, mode=B.MODE_SKIP, dry_run=False)
check("skip 模式：新增 2 / 跳过 1", (rep.added, rep.skipped) == (2, 1), rep.summary())
check("skip 模式：已存在的人一个字没改",
      conn.execute("SELECT name FROM person WHERE student_no='202311619'").fetchone()["name"] == "旧名字")

# ================================================================
print("\n[4] 名单同步：update 模式（关键安全性）")
# ================================================================
rep = B.sync_roster(conn, students, mode=B.MODE_UPDATE, dry_run=False)
row = conn.execute("SELECT * FROM person WHERE student_no='202311619'").fetchone()
check("update：姓名刷新", row["name"] == "张明", f"实际 {row['name']}")
check("update：班级/专业/电话补齐",
      row["class_name"] == "计科2301" and row["major"] == "计算机科学与技术"
      and row["phone"] == "111222333")
check("★ update 不覆盖 face_status",
      row["face_status"] == "active", f"实际 {row['face_status']}")
check("★ update 不覆盖 dept（院系）",
      row["dept"] == "数据科学与人工智能", f"实际 {row['dept']}")
check("update 写入了 web_sync_at", bool(row["web_sync_at"]))
check("person.id 未变（外键没断）",
      conn.execute("SELECT id FROM person WHERE student_no='202311619'").fetchone()["id"] == pid_before)
check("人脸样本还在", conn.execute("SELECT COUNT(*) AS n FROM face_feature").fetchone()["n"] == 1)

# 幂等：再跑一次 update，人数不变
cnt1 = conn.execute("SELECT COUNT(*) AS n FROM person").fetchone()["n"]
rep2 = B.sync_roster(conn, students, mode=B.MODE_UPDATE, dry_run=False)
cnt2 = conn.execute("SELECT COUNT(*) AS n FROM person").fetchone()["n"]
check("重复同步幂等（人数不变）", cnt1 == cnt2 == 3, f"{cnt1} → {cnt2}")
check("幂等时全部记为 update", rep2.updated == 3 and rep2.added == 0, rep2.summary())

# ================================================================
print("\n[5] 老库缺列时不得清空本地资料")
# ================================================================
n_before = conn.execute(
    "SELECT COUNT(*) AS n FROM person WHERE phone IS NOT NULL").fetchone()["n"]
B.sync_roster(conn, legacy, mode=B.MODE_UPDATE, dry_run=False)
still = conn.execute(
    "SELECT phone FROM person WHERE student_no='202311619'").fetchone()["phone"]
check("★ 缺列同步后本地电话不清空", still == "111222333", f"实际 {still!r}")

# ================================================================
print("\n[6] 同步不会删除本地多余的人")
# ================================================================
conn.execute("INSERT INTO person (student_no,name,face_status,created_at)"
             " VALUES ('999999999','只在本地的人','active','2026-10-01')")
conn.commit()
B.sync_roster(conn, students, mode=B.MODE_UPDATE, dry_run=False)
alive = conn.execute(
    "SELECT COUNT(*) AS n FROM person WHERE student_no='999999999'").fetchone()["n"]
check("★ 本地独有的人不被删", alive == 1)

# ================================================================
print("\n[7] 考勤导出")
# ================================================================
# 按学号现查 id —— 前面的用例增删过，不能假设自增 id
pid_chen = conn.execute("SELECT id FROM person WHERE student_no='202311619'").fetchone()["id"]
pid_wu = conn.execute("SELECT id FROM person WHERE student_no='202301001'").fetchone()["id"]
conn.execute("INSERT INTO attendance (person_id,ts,session_key,method,similarity,"
             "runner_up_sim,sharpness,brightness) VALUES (?,'2026-11-10 08:01:02',"
             "'2026-11-10-AM','face',0.6200,0.3100,41.2,120.5)", (pid_chen,))
conn.execute("INSERT INTO attendance (person_id,ts,session_key,method,similarity,"
             "runner_up_sim,sharpness,brightness) VALUES (?,'2026-11-10 08:05:00',"
             "'2026-11-10-PM','face',0.5100,0.4900,33.0,98.0)", (pid_wu,))
conn.commit()

recs = B.export_attendance(conn)
check("导出 2 条", len(recs) == 2, f"实际 {len(recs)}")
check("按时间正序返回", recs[0]["ts"] < recs[1]["ts"])
r = recs[0]
check("带学号/姓名/班级", r["student_no"] == "202311619" and r["name"] == "张明"
      and r["class_name"] == "计科2301")
check("带诊断字段", r["sharpness"] == 41.2 and r["brightness"] == 120.5)
check("gap = sim − runner_up", abs(r["gap"] - 0.31) < 1e-6, f"实际 {r['gap']}")

am = B.export_attendance(conn, session_key="2026-11-10-AM")
check("按时段筛选", len(am) == 1 and am[0]["session_key"] == "2026-11-10-AM")
since = B.export_attendance(conn, since="2026-11-10 08:03")
check("按时间窗筛选", len(since) == 1, f"实际 {len(since)}")
lim = B.export_attendance(conn, limit=1)
check("limit 生效", len(lim) == 1)

payload = B.build_export_payload(recs)
check("信封含 schema/version", payload["schema"] == B.EXPORT_SCHEMA
      and payload["count"] == 2 and len(payload["records"]) == 2)
json.dumps(payload, ensure_ascii=False)      # 必须可序列化
check("payload 可 JSON 序列化", True)

stats = B.attendance_stats(conn)
check("统计正确", stats["records"] == 2 and stats["people"] == 2
      and stats["sessions"] == 2, f"{stats}")

conn.close()

# ================================================================
print("\n[8] 参数校验")
# ================================================================
try:
    c2 = sqlite3.connect(":memory:")
    c2.row_factory = sqlite3.Row
    c2.executescript(OLD_SCHEMA)
    add_bridge_columns(c2)
    B.sync_roster(c2, students, mode="merge")
    check("非法 mode → ValueError", False)
except ValueError:
    check("非法 mode → ValueError", True)
finally:
    c2.close()

# 姓名为空的行单独记 error，不影响其它行
c3 = sqlite3.connect(":memory:")
c3.row_factory = sqlite3.Row
c3.executescript(OLD_SCHEMA)
add_bridge_columns(c3)
rep3 = B.sync_roster(c3, [
    B.WebStudent("A001", ""),
    B.WebStudent("A002", "有名字"),
], mode=B.MODE_UPDATE)
check("空姓名记 error 但不中断", rep3.errors == 1 and rep3.added == 1, rep3.summary())
check("空姓名的人没入库",
      c3.execute("SELECT COUNT(*) AS n FROM person WHERE student_no='A001'").fetchone()["n"] == 0)
c3.close()

print()
print(f"通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
