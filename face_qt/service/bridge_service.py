"""service.bridge_service —— 桌面端与 Web 管理端之间的数据桥。

**为什么需要这一层**

本项目有两个形态，各管一份数据：

    Web 管理端（FastAPI + Vue）     桌面识别引擎（本仓库，PyQt6）
    students 表（学生 CRUD）    ←→    person 表（识别用名单）
    faces + Milvus（512 维）         face_feature（128 维）
    ——                               attendance（打卡记录）

两端的**人脸引擎不同、向量维度不同**，脸库本来就不该共享（见
`docs/人脸识别系统_设计方案(2).md` 的选型讨论）。但「有哪些学生」和
「谁在什么时候打了卡」这两件事，两端必须说同一套话 —— 否则 Web 端
刚加的转学生，桌面端要人工再录一遍；桌面端打的卡，教务在 Web 端也看不见。

本模块只做这两件事，不碰人脸向量：

    1. `read_web_students()` + `sync_roster()`   名单：Web → 桌面
    2. `export_attendance()`                     考勤：桌面 → Web

**设计原则**

· 学号（student_no）是两端唯一的连接键，其余字段都是随行附送的描述信息。
· 同步**绝不覆盖** `face_status` —— 那是桌面端「这个人到底录没录脸」的
  权威状态，Web 端的 0/1 只是它自己的冗余标记，语义不等价
  （Web 端 face_status=1 指"有脸照"，桌面端 active/disabled 指"是否启用"）。
· 冲突一律「保留本地」，因为本地是当场采集的真实状态。
· 所有写操作都走 `person_repo`，不在这里直接拼 SQL —— 一处改 schema 只改一处。

**边界（诚实说明）**

· 不做实时同步。Web 端新增学生后，要手动跑一次 `tools/sync_from_web.py`。
· 不做删除同步。Web 端删了学生，桌面端不会自动删 —— 因为本地可能已经有
  他的脸和打卡记录，静默删除会造成数据丢失。要删请在桌面端「学生管理」里删。
· Web 端目前没有 attendance 表，导出的是标准 JSON，由 Web 端自行导入。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from repository import person_repo

# ================================================================
# 常量
# ================================================================
# Web 管理端默认库位置（可用 --web-db 覆盖）
WEB_DB_DEFAULT = Path(r"D:\上课项目\text9.18\data\db.sqlite")

# 与 person_admin_service 保持一致的两档重复策略
MODE_SKIP = "skip"        # 学号已存在 → 跳过（默认，最安全）
MODE_UPDATE = "update"    # 学号已存在 → 更新姓名/班级/专业/联系方式（不动人脸、不动状态）

# Web 端 students 表里我们关心的列
WEB_COLUMNS = ("student_no", "name", "gender", "class_name", "major", "phone", "face_status")

EXPORT_SCHEMA = "attendance.v1"


# ================================================================
# 数据结构
# ================================================================
@dataclass(frozen=True)
class WebStudent:
    """Web 端一条学生记录（只取两边共有的、与业务有关的列）。"""

    student_no: str
    name: str
    gender: str | None = None
    class_name: str | None = None
    major: str | None = None
    phone: str | None = None
    face_status: int = 0


@dataclass
class SyncRow:
    """同步的单行结果。"""

    student_no: str
    name: str
    action: str = ""          # add / update / skip / error
    message: str = ""


@dataclass
class SyncReport:
    """一次名单同步的完整结果。"""

    web_db: str = ""
    mode: str = MODE_SKIP
    dry_run: bool = True
    total: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    errors: int = 0
    rows: list[SyncRow] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return self.added + self.updated

    def summary(self) -> str:
        verb_add = "将新增" if self.dry_run else "已新增"
        verb_upd = "将更新" if self.dry_run else "已更新"
        return (f"{verb_add} {self.added} 人 · {verb_upd} {self.updated} 人"
                f" · 跳过 {self.skipped} 人 · 错误 {self.errors} 行（共 {self.total} 行）")

    def error_rows(self) -> list[SyncRow]:
        return [r for r in self.rows if r.action == "error"]


class BridgeError(RuntimeError):
    """桥接层能明确说清的失败（路径不对、表不存在等）。"""


# ================================================================
# 一、读 Web 端名单
# ================================================================
def open_web_db(web_db_path) -> sqlite3.Connection:
    """以**只读**方式打开 Web 端的库。

    只读是刻意的：这一层绝不该有能力改坏另一个系统的主库。
    即使代码写错、即使路径指到了生产库，SQLite 也会直接拒写。
    """
    p = Path(web_db_path)
    if not p.exists():
        raise BridgeError(f"Web 端数据库不存在：{p}")
    try:
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:  # pragma: no cover - 极少触发
        raise BridgeError(f"打不开 Web 端数据库：{exc}") from exc
    conn.row_factory = sqlite3.Row
    return conn


def read_web_students(web_db_path) -> list[WebStudent]:
    """读 Web 端 `students` 表，按学号排序返回。

    Raises:
        BridgeError: 库不存在 / 没有 students 表 / 缺必要列。
    """
    conn = open_web_db(web_db_path)
    try:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(students)")}
        if not cols:
            raise BridgeError(
                "这个库里没有 students 表 —— 请确认 --web-db 指向 Web 管理端的 db.sqlite"
            )
        missing = [c for c in ("student_no", "name") if c not in cols]
        if missing:
            raise BridgeError(f"students 表缺必要列：{', '.join(missing)}")

        # 缺的列（如 gender / phone）可能是老版本库，用 NULL 兜底，不报错
        def pick(name: str) -> str:
            return name if name in cols else f"NULL AS {name}"

        sql = (
            "SELECT " + ", ".join(pick(c) for c in WEB_COLUMNS) +
            " FROM students ORDER BY student_no"
        )
        out: list[WebStudent] = []
        for r in conn.execute(sql):
            no = str(r["student_no"] or "").strip()
            name = str(r["name"] or "").strip()
            if not no:
                continue                       # 学号为空的行直接忽略（没有连接键）
            out.append(WebStudent(
                student_no=no,
                name=name,
                gender=_clean(r["gender"]),
                class_name=_clean(r["class_name"]),
                major=_clean(r["major"]),
                phone=_clean(r["phone"]),
                face_status=int(r["face_status"] or 0),
            ))
        return out
    finally:
        conn.close()


def _clean(v) -> str | None:
    """空字符串归一成 None —— 让「没有这个信息」和「信息是空串」在库里长得一样。"""
    if v is None:
        return None
    s = str(v).strip()
    return s or None


# ================================================================
# 二、写桌面端 person 表
# ================================================================
def sync_roster(
    conn: sqlite3.Connection,
    students: list[WebStudent],
    *,
    mode: str = MODE_SKIP,
    dry_run: bool = False,
    web_db: str = "",
) -> SyncReport:
    """把 Web 端名单 upsert 进本地 person 表。

    Args:
        mode:    `skip` 已存在则跳过；`update` 已存在则刷新姓名/班级/专业/联系方式。
        dry_run: True → 只判断会发生什么，不写库。
        web_db:  仅用于报告展示。

    Returns:
        SyncReport。

    ★ **永不触碰 face_status**：那是本地「录没录脸」的权威状态。
      也永不触碰 dept —— Web 端没有院系字段，本地 dept 可能是人工导入的，
      拿专业去覆盖院系是错的。
    """
    if mode not in (MODE_SKIP, MODE_UPDATE):
        raise ValueError(f"mode 只能是 {MODE_SKIP} / {MODE_UPDATE}，实际 {mode!r}")

    rep = SyncReport(web_db=str(web_db), mode=mode, dry_run=dry_run, total=len(students))
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for stu in students:
        item = SyncRow(student_no=stu.student_no, name=stu.name)

        if not stu.name:
            item.action = "error"
            item.message = "姓名为空"
            rep.errors += 1
            rep.rows.append(item)
            continue

        exists = person_repo.exists(conn, stu.student_no)
        try:
            if not exists:
                item.action = "add"
                if not dry_run:
                    person_repo.create_person(
                        conn, stu.student_no, stu.name,
                        gender=stu.gender, class_name=stu.class_name,
                        major=stu.major, phone=stu.phone, web_sync_at=now,
                    )
                rep.added += 1
            elif mode == MODE_UPDATE:
                item.action = "update"
                if not dry_run:
                    person_repo.update_profile(
                        conn, stu.student_no,
                        name=stu.name, gender=stu.gender, class_name=stu.class_name,
                        major=stu.major, phone=stu.phone, web_sync_at=now,
                    )
                rep.updated += 1
            else:
                item.action = "skip"
                item.message = "学号已存在（--update 可刷新资料）"
                rep.skipped += 1
        except Exception as exc:                       # noqa: BLE001 - 逐行隔离
            item.action = "error"
            item.message = f"写入失败：{exc}"
            rep.errors += 1

        rep.rows.append(item)

    return rep


# ================================================================
# 三、导出考勤给 Web 端
# ================================================================
def export_attendance(
    conn: sqlite3.Connection,
    *,
    session_key: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """把 attendance 连 person 导出成标准记录（不写文件，只返回数据）。

    Args:
        session_key: 只导出某个时段，如 `2026-11-10-AM`。
        since/until: 时间窗，ISO8601 前缀比较（`2026-11-10` 即可匹配当天）。
        limit:      最多导多少条（按时间倒序取，导完再正序返回）。

    Returns:
        list[dict]，每条含学号/姓名/班级 + 打卡时间 + 相似度与门控诊断字段。

    为什么带诊断字段：Web 端展示打卡结果时，只给「已打卡」是不够的 ——
    教务真正会问的是「为什么这个人没识别出来」，那答案在 similarity /
    runner_up_sim / sharpness / brightness 里。
    """
    where, args = [], []
    if session_key:
        where.append("a.session_key = ?")
        args.append(session_key)
    if since:
        where.append("a.ts >= ?")
        args.append(since)
    if until:
        where.append("a.ts <= ?")
        args.append(until)

    sql = (
        "SELECT p.student_no, p.name, p.class_name, p.major, "
        "       a.ts, a.session_key, a.method, a.similarity, a.runner_up_sim, "
        "       a.sharpness, a.brightness "
        "FROM attendance a JOIN person p ON p.id = a.person_id "
        + ("WHERE " + " AND ".join(where) + " " if where else "")
        + "ORDER BY a.ts DESC"
        + (f" LIMIT {int(limit)}" if limit else "")
    )

    rows = conn.execute(sql, args).fetchall()

    out: list[dict] = []
    for r in rows:
        sim = r["similarity"]
        run = r["runner_up_sim"]
        gap = None if (sim is None or run is None) else round(float(sim) - float(run), 4)
        out.append({
            "student_no": r["student_no"],
            "name": r["name"],
            "class_name": r["class_name"],
            "major": r["major"],
            "ts": r["ts"],
            "session_key": r["session_key"],
            "method": r["method"],
            "similarity": sim,
            "runner_up_sim": run,
            "gap": gap,
            "sharpness": r["sharpness"],
            "brightness": r["brightness"],
        })

    out.reverse()          # 统一成正序返回（调用方看日志更顺）
    return out


def attendance_stats(conn: sqlite3.Connection) -> dict:
    """一眼看清本地考勤规模（CLI 汇总行用）。"""
    row = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT person_id) AS people, "
        "       COUNT(DISTINCT session_key) AS sessions, "
        "       MIN(ts) AS first_ts, MAX(ts) AS last_ts "
        "FROM attendance"
    ).fetchone()
    return {
        "records": int(row["n"]),
        "people": int(row["people"]),
        "sessions": int(row["sessions"]),
        "first_ts": row["first_ts"],
        "last_ts": row["last_ts"],
    }


def build_export_payload(records: list[dict], *, note: str = "") -> dict:
    """包一层信封，让 Web 端能判断「这是什么、要不要收」。"""
    return {
        "schema": EXPORT_SCHEMA,
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "desktop-face-engine",
        "note": note,
        "count": len(records),
        "records": records,
    }
