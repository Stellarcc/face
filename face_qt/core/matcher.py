"""core.matcher —— 1:N 人脸匹配（M4 第四环）。

设计依据：设计方案 6.1 / 6.2 / 6.3 / 6.6，实施方案 T4-1~T4-5。

链路：
    查询特征 (128,) ──► gallery(N,128) @ query ──► 相似度向量 (N,)
                                                      │
                                        ┌─────────────┴─────────────┐
                                    top1 / top2              按 person 聚合
                                        │                        │
                                   阈值 / gap 判定            同人取最大值

四个必须记住的点
================

1. **gallery 必须缓存为实例属性（T4-1，6.1 节的性能命门）**。
   `np.stack` 40 人 × 5 张 = 200 行，看着不多，但每帧重建会让帧率从
   25 掉到 3（设计方案 6.6 失效模式 #4）。所以本类的 `gallery` 是
   **构建时算一次的 numpy 矩阵**，`reload()` 只在录入成功 / 人工增删后调用。

2. **★ 同一人有 5 张样本 → 必须先按 person 聚合，再取 top1/top2**。
   直接对 N 行特征做 argsort 会得到一个**假 gap**：同一人的 5 张样本
   彼此相似度极高（去重阈值都到 0.92），它们会把 top1~top5 全占满，
   于是 `top1 - top2 ≈ 0`，永远落在「疑似张冠李戴」分支。
   正确的是：先把每人的样本归并成「该人的最高相似度」，再在**人**之间排 top1/top2。
   这是 6.3 节 `gap = top1_sim - top2_sim` 能成立的前提。

3. **拒识分支不可省（T4-3，6.6 失效模式 #1）**。
   `max_sim < THRESHOLD` → 必须返回 `matched=False`，不能强行取 top1。
   1:N 的错误率随库增大单调上升（6.3 节表），没有下限就是"陌生人被认成某人"。

4. **本模块不做**：门控、特征提取、写库、界面。那些分别是
   service.attend_service 与界面层的事。matcher 是**纯计算**——
   输入一个 128 维单位向量，输出一个 MatchResult，没有副作用，
   所以它可以脱离摄像头、脱离数据库单独测试。

置信分档（设计方案 6.4 阈值表）
    ≥ THRESHOLD_SURE   (0.60) → "确定"   直接通过，记日志
    ≥ THRESHOLD_LIKELY (0.45) → "大概率" 通过，记日志
    ≥ THRESHOLD        (0.363)→ "边界"   通过但标 uncertain
    <  THRESHOLD              → 拒识

注意：`THRESHOLD = 0.363` 是 SFace 在 LFW 5740 人上的出厂值，
**本项目要在 M5 用五连测数据定档**（设计方案 6.3 说目标 0.40~0.45）。
本模块只读 config，绝不硬编码阈值。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from core.recognizer import l2_normalize  # noqa: E402


# ---------------------------------------------------------------- 结果对象

@dataclass
class Candidate:
    """一个候选人的聚合结果（同人取最高相似度）。"""
    person_id: int
    name: str = ""
    student_no: str = ""
    sim: float = 0.0             # 该人所有样本里的最高相似度
    n_samples: int = 0           # 该人有几张样本进了库
    best_index: int = -1         # 命中的是第几行（调试用）


@dataclass
class MatchResult:
    """一次 1:N 匹配的完整结论。界面与服务只认这个对象。"""

    matched: bool = False         # 是否命中（通过了阈值）
    code: str = ""                # OK / LOW / UNKNOWN / EMPTY / ERR
    message: str = ""             # 给用户看的中文

    # ── 命中信息 ──────────────────────────────────────────────
    person_id: int | None = None
    name: str = ""
    student_no: str = ""
    similarity: float = 0.0       # top1 相似度
    runner_up_sim: float = 0.0    # 第二**人**相似度（诊断字段，要落库）
    gap: float = 0.0              # similarity - runner_up_sim

    # ── 判定 ────────────────────────────────────────────────
    confidence: str = ""          # sure / likely / borderline / none
    uncertain: bool = False       # gap 太小 → 需人工确认
    reason: str = ""              # 判定理由（诊断/日志）

    # ── 上下文 ──────────────────────────────────────────────
    n_persons: int = 0            # gallery 里有几个人
    n_gallery: int = 0            # gallery 里有几行特征
    runner_up_name: str = ""      # 第二名人（相似脸提示用）
    candidates: list[Candidate] = field(default_factory=list)  # top-k


# ---------------------------------------------------------------- 匹配器

class Matcher:
    """1:N 匹配器。gallery 在构建时（或 reload 时）算一次，之后每帧只做一次 matmul。

    用法 A（推荐，走数据库）：
        m = Matcher.from_conn(conn)
        r = m.match(feat)
        ... 录入成功后 ...
        m.reload(conn)

    用法 B（测试 / 手工指定）：
        m = Matcher(features, meta)
    """

    def __init__(self, features=None, meta=None,
                 *, threshold: float | None = None,
                 gap_min: float | None = None):
        """
        Args:
            features: (N,128) float32 或 可迭代的 128 维向量。None → 空库。
            meta:     与 features 等长的 list[dict]，至少含
                      {"person_id", "name", "student_no"}。
            threshold: 覆盖 C.Recognize.THRESHOLD（测试用）。
            gap_min:   覆盖 C.Recognize.GAP_MIN（测试用）。
        """
        self._threshold = threshold
        self._gap_min = gap_min
        self._gallery: np.ndarray = np.zeros((0, C.Recognize.FEATURE_DIM), np.float32)
        self._meta: list[dict] = []
        self._person_ids: np.ndarray = np.zeros((0,), np.int64)
        self.set_gallery(features, meta)

    # ------------------------------------------------------------ 阈值

    @property
    def threshold(self) -> float:
        return (C.Recognize.THRESHOLD if self._threshold is None
                else float(self._threshold))

    @property
    def gap_min(self) -> float:
        return (C.Recognize.GAP_MIN if self._gap_min is None
                else float(self._gap_min))

    # ------------------------------------------------------------ gallery

    def set_gallery(self, features, meta) -> None:
        """重设 gallery（同步重建索引）。features 为空 → 空 gallery。

        这是**唯一**会碰 self._gallery 的地方，保证矩阵与 meta、
        与 person_ids 三者永远等长 —— 否则 sims 的下标会串位，
        "相似度最高的是 A、返回的却是 B"。
        """
        if features is None or (hasattr(features, "__len__") and len(features) == 0):
            self._gallery = np.zeros((0, C.Recognize.FEATURE_DIM), np.float32)
            self._meta = []
            self._person_ids = np.zeros((0,), np.int64)
            return

        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            self._gallery = np.zeros((0, C.Recognize.FEATURE_DIM), np.float32)
            self._meta = []
            self._person_ids = np.zeros((0,), np.int64)
            return
        if arr.shape[1] != C.Recognize.FEATURE_DIM:
            raise ValueError(
                f"gallery 特征维度应为 {C.Recognize.FEATURE_DIM}，实际 {arr.shape[1]}")

        meta = list(meta or [])
        if len(meta) != arr.shape[0]:
            raise ValueError(
                f"meta 长度({len(meta)}) 与特征行数({arr.shape[0]}) 不一致")

        # ★ 存成 C 连续矩阵，让每帧的 `gallery @ q` 走最快路径
        self._gallery = np.ascontiguousarray(arr)
        self._meta = meta
        self._person_ids = np.asarray(
            [int(m["person_id"]) for m in meta], dtype=np.int64)

    @property
    def gallery(self) -> np.ndarray:
        """(N,128) 特征矩阵。这是缓存本体，每帧被 matmul，**不要改它**。"""
        return self._gallery

    @property
    def meta(self) -> list[dict]:
        return list(self._meta)

    @property
    def n_features(self) -> int:
        return int(self._gallery.shape[0])

    @property
    def n_persons(self) -> int:
        return len(set(self._person_ids.tolist())) if self.n_features else 0

    @property
    def empty(self) -> bool:
        return self.n_features == 0

    def reload(self, conn) -> int:
        """从数据库重载 gallery（T4-8：录入成功后调它）。

        只加载 `face_status='active'` 的特征（T4-5）——
        feature_repo.load_gallery 的 SQL 里已经带了这个过滤条件，
        已注销学生不会进 gallery，也就无法打卡（6.6 失效模式 #5）。

        Returns:
            当前 gallery 的特征行数。
        """
        from repository import feature_repo  # 延迟导入，避免 core→repository 反向依赖
        feats, meta = feature_repo.load_gallery(conn)
        self.set_gallery(feats, meta)
        return self.n_features

    @classmethod
    def from_conn(cls, conn, **kw) -> "Matcher":
        m = cls(None, None, **kw)
        m.reload(conn)
        return m

    # ------------------------------------------------------------ 匹配

    def match(self, query_feature, *, top_k: int = 5) -> MatchResult:
        """把一个查询特征和 gallery 比一遍，返回 MatchResult。

        Args:
            query_feature: (128,) 或 (1,128)。**允许非单位向量**——
                           本方法内部会先 L2 归一化（幂等，已归一化的不改变）。
            top_k: 返回多少个候选（按人聚合后）。

        绝不抛异常，失败也返回带 code="ERR" 的 MatchResult ——
        识别是每帧调用的热路径，一个未捕获的异常会直接杀掉采集线程。
        """
        try:
            return self._match(query_feature, top_k=top_k)
        except Exception as exc:  # pragma: no cover - 防御性
            return MatchResult(
                matched=False, code="ERR",
                message=f"❌ 匹配出错: {exc}", reason=str(exc),
                n_persons=self.n_persons, n_gallery=self.n_features)

    def _match(self, query_feature, *, top_k: int) -> MatchResult:
        if query_feature is None:
            return MatchResult(False, "ERR", "❌ 特征为空", reason="query is None")

        q = np.asarray(query_feature, dtype=np.float32).reshape(-1)
        if q.shape[0] != C.Recognize.FEATURE_DIM:
            return MatchResult(
                False, "ERR",
                f"❌ 特征维度错误（{q.shape[0]}≠{C.Recognize.FEATURE_DIM}）",
                reason="bad feature dim")
        q = l2_normalize(q)

        if self.empty:
            return MatchResult(
                False, "EMPTY", "❌ 库里还没有样本，请先录入",
                reason="gallery empty",
                n_persons=0, n_gallery=0)

        # ── 1:N 匹配：一次 matmul（设计方案 6.1）──────────────────
        sims = self._gallery @ q                      # (N,) 实测 0.0081 ms
        sims = np.asarray(sims).reshape(-1)

        # ── 按 person 聚合：每人只留最高相似度（见模块 docstring 第 2 条）──
        cands = self._aggregate(sims)
        if not cands:
            return MatchResult(
                False, "ERR", "❌ 候选为空", reason="no candidates",
                n_persons=self.n_persons, n_gallery=self.n_features)

        top1 = cands[0]
        top2 = cands[1] if len(cands) >= 2 else None
        runner = top2.sim if top2 is not None else 0.0
        gap = top1.sim - runner

        res = MatchResult(
            person_id=None, name="", student_no="",
            similarity=float(top1.sim), runner_up_sim=float(runner),
            gap=float(gap),
            n_persons=self.n_persons, n_gallery=self.n_features,
            runner_up_name=(top2.name if top2 is not None else ""),
            candidates=cands[:max(1, int(top_k))],
        )

        # ── 拒识分支（T4-3，6.6 失效模式 #1）─────────────────────
        if top1.sim < self.threshold:
            res.matched = False
            res.code = "UNKNOWN"
            res.confidence = "none"
            res.reason = (f"top1={top1.sim:.3f} < 阈值 {self.threshold:.3f}"
                          + (f"（最像 {top1.name}）" if top1.name else ""))
            res.message = (f"❌ 未识别（最像 {top1.name} {top1.sim:.2f}，未达阈值）"
                           if top1.name else "❌ 未识别（陌生人）")
            res.name = ""            # ★ 拒识时不暴露姓名，避免误导
            res.student_no = ""
            return res

        # ── 命中 ──────────────────────────────────────────────
        res.matched = True
        res.person_id = top1.person_id
        res.name = top1.name
        res.student_no = top1.student_no

        if top1.sim >= C.Recognize.THRESHOLD_SURE:
            res.confidence = "sure"
            res.code = "OK"
        elif top1.sim >= C.Recognize.THRESHOLD_LIKELY:
            res.confidence = "likely"
            res.code = "OK"
        else:
            res.confidence = "borderline"
            res.code = "LOW"          # 边界地带：通过，但界面要标出来

        # ── 相似脸 gap 判断（T4-4，6.3 相似脸兜底）───────────────
        if gap < self.gap_min:
            res.uncertain = True
            if top2 is not None and top2.name:
                res.reason = (f"top1={top1.sim:.3f} top2={top2.sim:.3f} "
                              f"gap={gap:.3f} < {self.gap_min:.2f}（与 {top2.name} 太像）")
                res.message = (f"⚠️ 可能是 {top1.name}，但与 {top2.name} 太像"
                               f"（差距 {gap:.2f}），请人工确认")
            else:
                res.reason = f"gap={gap:.3f} < {self.gap_min:.2f}"
                res.message = "⚠️ 相似度接近，请人工确认"
        else:
            res.reason = (f"top1={top1.sim:.3f} top2={runner:.3f} "
                          f"gap={gap:.3f} ≥ {self.gap_min:.2f}")
            res.message = f"✅ {res.name}（相似度 {top1.sim:.2f}）"

        return res

    # ------------------------------------------------------------ 内部

    def _aggregate(self, sims: np.ndarray) -> list[Candidate]:
        """按 person_id 归并，每人取最高相似度，按相似度降序返回。"""
        best: dict[int, Candidate] = {}
        pids = self._person_ids
        for i in range(sims.shape[0]):
            pid = int(pids[i])
            s = float(sims[i])
            cur = best.get(pid)
            if cur is None:
                m = self._meta[i]
                best[pid] = Candidate(
                    person_id=pid,
                    name=m.get("name", "") or "",
                    student_no=m.get("student_no", "") or "",
                    sim=s, n_samples=1, best_index=i)
            else:
                cur.n_samples += 1
                if s > cur.sim:
                    cur.sim = s
                    cur.best_index = i
        return sorted(best.values(), key=lambda c: -c.sim)

    # ------------------------------------------------------------ 便捷

    @staticmethod
    def similarity(a, b) -> float:
        """两个特征（任意模长）的余弦相似度。"""
        return float(np.dot(l2_normalize(a), l2_normalize(b)))


# ---------------------------------------------------------------- 纯函数接口
# 让调用方不必持有 Matcher 也能做一次性匹配（测试、诊断脚本用）。

def match_feature(query_feature, gallery, meta, *,
                  threshold: float | None = None,
                  gap_min: float | None = None,
                  top_k: int = 5) -> MatchResult:
    """一次性 1:N 匹配（无缓存）。语义与 Matcher.match 完全一致。"""
    return Matcher(gallery, meta, threshold=threshold,
                   gap_min=gap_min).match(query_feature, top_k=top_k)


def aggregate_by_person(sims, person_ids) -> list[Candidate]:
    """把逐行相似度按 person 归并成 Candidate 列表（降序）。

    单独暴露出来便于测试「假 gap」那条设计决策。
    """
    m = Matcher.__new__(Matcher)
    m._gallery = np.zeros((0, C.Recognize.FEATURE_DIM), np.float32)
    m._meta = [{"person_id": int(p), "name": "", "student_no": ""}
               for p in person_ids]
    m._person_ids = np.asarray(list(person_ids), dtype=np.int64)
    return m._aggregate(np.asarray(sims, dtype=np.float32).reshape(-1))
