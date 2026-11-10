"""service.roster_service —— 学生名单（录入页主列表）的**采集视角**读模型。

★★ 职责边界（2026-10-20 拆分）★★
    本模块只回答「**采集得怎么样**」：
        · 每人各姿态桶采了几张、还缺什么、算不算完成
        · 清空某人的样本以便重采（`clear_samples`）

    **学生基本信息（学号/姓名/院系）的增删改不在这里** —— 那是
    `service.person_admin_service` 的事。为什么要分：
        「改名单」是教务的活（办公室、批量、一学期一次），
        「采人脸」是采集员的活（摄像头前、现场、逐个），
        两者的权限、频率、地点都不同。分开后将来接 Web 管理端，
        只换 person_admin_service，采集端一行不用改。

数据来源（只读推导，不缓存）：
    person          → 学号 / 姓名 / 院系 / face_status
    face_feature    → 各姿态桶的样本数（pose 为 NULL 的是 v2.4 之前的旧样本）
    attendance      → 该生累计打卡条数（删除确认要写清影响面）

★ 「样本」与「状态」是两个不同概念（设计方案 6.2）：
    样本 = 采集完成度（数字，`5/5 · 已满` / `3/5 · 缺正×2、左、右` / `— 未采集`）
    状态 = 采集阶段（文字，`已录入` / `采集中 3/5` / `未采集` / `已录入（旧版）`）
           + 停用状态（`已停用`）—— 停用会覆盖采集阶段，因为它是更高的语义
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from core import config as C
from repository import attendance_repo as att_repo
from repository import db as rdb
from repository import feature_repo, person_repo, photo_repo

from .photo_backup import backup_person_photos

# ---------------------------------------------------------------- 常量
POSE_QUOTA: dict[str, int] = dict(C.Recognize.POSE_QUOTA)   # 正3 / 左1 / 右1
QUOTA_TOTAL = sum(POSE_QUOTA.values())                      # = 5
POSE_ORDER = ("front", "left", "right")
POSE_LABEL = {"front": "正脸", "left": "左侧脸", "right": "右侧脸"}
POSE_SHORT = {"front": "正", "left": "左", "right": "右"}

# 状态配色（浅色主题，设计方案第七节）
C_OK = "#15803D"       # 已满 / 已录入
C_INFO = "#1F6FEB"     # 采集中
C_MUTED = "#9CA3AF"    # 未采集
C_WARN = "#B45309"     # 旧版（需要重采，但不是错误）


# ================================================================
# 读模型
# ================================================================
@dataclass(frozen=True)
class RosterRow:
    """名单里的一行（某位学生的采集状态快照）。"""

    person_id: int
    student_no: str
    name: str
    dept: str = ""
    n_front: int = 0
    n_left: int = 0
    n_right: int = 0
    n_unlabeled: int = 0        # pose=NULL 的旧样本
    n_attendance: int = 0
    face_status: str = "active"  # active / disabled（停用后不参与识别）

    # ---------------------------------------------------------- 派生量
    @property
    def is_active(self) -> bool:
        return self.face_status != "disabled"

    @property
    def can_capture(self) -> bool:
        """能否为这个人采集样本。

        停用的人不该再采 —— 他都不参与识别了，采了也没用。
        要采必须先「启用」（`person_admin_service.enable_person`）。
        """
        return self.is_active

    @property
    def n_total(self) -> int:
        return self.n_front + self.n_left + self.n_right + self.n_unlabeled

    @property
    def is_legacy(self) -> bool:
        """含 v2.4 之前的旧样本 → 无法按新配比判定完成。"""
        return self.n_unlabeled > 0

    @property
    def missing(self) -> dict[str, int]:
        """各桶还差几张（只看 front/left/right）。"""
        got = {"front": self.n_front, "left": self.n_left, "right": self.n_right}
        return {p: max(0, int(POSE_QUOTA.get(p, 0)) - int(got.get(p, 0)))
                for p in POSE_ORDER}

    @property
    def is_complete(self) -> bool:
        """完成 = 三个桶都达配额（正脸 3 + 左 1 + 右 1）。"""
        return all(v <= 0 for v in self.missing.values())

    @property
    def missing_text(self) -> str:
        """`正脸×2、左侧脸`；齐了返回空串。"""
        parts = []
        for p in POSE_ORDER:
            n = self.missing[p]
            if n > 0:
                parts.append(f"{POSE_LABEL[p]}×{n}" if n > 1 else POSE_LABEL[p])
        return "、".join(parts)

    @property
    def missing_short(self) -> str:
        """紧凑版（表格列用）：`正×2、左、右`。"""
        parts = []
        for p in POSE_ORDER:
            n = self.missing[p]
            if n > 0:
                parts.append(f"{POSE_SHORT[p]}×{n}" if n > 1 else POSE_SHORT[p])
        return "、".join(parts)

    # ---------------------------------------------------------- 文案
    @property
    def sample_text(self) -> str:
        """「样本」列（完成度）。"""
        if self.n_total == 0:
            return "— 未采集"
        if self.is_legacy:
            # 旧样本没有姿态标记 → 不显示 0/5（免得误以为没采集）
            return f"{self.n_total} 张 · 旧版"
        if self.is_complete:
            return f"{self.n_total}/{QUOTA_TOTAL} · 已满"
        return f"{self.n_total}/{QUOTA_TOTAL} · 缺{self.missing_short}"

    @property
    def status_text(self) -> str:
        """「状态」列（阶段）。停用优先于采集阶段 —— 那是更高的语义。"""
        if not self.is_active:
            return "已停用"
        if self.n_total == 0:
            return "未采集"
        if self.is_legacy:
            return "已录入（旧版）"
        if self.is_complete:
            return "已录入"
        return f"采集中 {self.n_total}/{QUOTA_TOTAL}"

    @property
    def status_color(self) -> str:
        if not self.is_active:
            return C_MUTED
        if self.n_total == 0:
            return C_MUTED
        if self.is_legacy:
            return C_WARN
        if self.is_complete:
            return C_OK
        return C_INFO


# ================================================================
# 查询
# ================================================================
def list_roster(conn: sqlite3.Connection) -> list[RosterRow]:
    """列出全部学生及其采集状态（按 person.id 稳定排序）。"""
    rows: list[RosterRow] = []
    for p in person_repo.list_all(conn):
        pid = int(p["id"])
        pc = feature_repo.pose_counts(conn, pid)
        keys = p.keys()
        rows.append(RosterRow(
            person_id=pid,
            student_no=p["student_no"] or "",
            name=p["name"] or "",
            dept=(p["dept"] or "") if "dept" in keys else "",
            n_front=int(pc.get("front", 0)),
            n_left=int(pc.get("left", 0)),
            n_right=int(pc.get("right", 0)),
            n_unlabeled=int(pc.get("unlabeled", 0)),
            n_attendance=att_repo.count_by_person(conn, pid),
            face_status=((p["face_status"] or "active")
                         if "face_status" in keys else "active"),
        ))
    return rows


def get_row(conn: sqlite3.Connection, student_no: str) -> RosterRow | None:
    for r in list_roster(conn):
        if r.student_no == student_no:
            return r
    return None


# ================================================================
# 写：只保留「采集视角」的动作 —— 清空样本来重采
# ================================================================
# ★ 学生的「新增 / 改信息 / 停用 / 彻底删除」都不在这里，
#   见 service/person_admin_service.py。
def clear_samples(conn: sqlite3.Connection, student_no: str, *,
                  backup_tag: str = "ui_clear") -> tuple[int, Path | None]:
    """清空某人的**全部样本**（保留档案与考勤）——「重新采集」用。

    Returns:
        (被清掉的样本数, 照片备份目录或 None)
    """
    row = get_row(conn, student_no)
    if row is None:
        return 0, None
    bak = backup_person_photos(conn, row.person_id, row.student_no, backup_tag)
    with rdb.transaction(conn):
        feature_repo.delete_by_person(conn, row.person_id, commit=False)
        photo_repo.delete_by_person(conn, row.person_id, commit=False)
    return row.n_total, bak
