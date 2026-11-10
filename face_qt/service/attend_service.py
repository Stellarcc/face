"""service.attend_service —— M4 人脸识别 + 考勤打卡业务。

设计依据：实施方案 T4-1~T4-8、设计方案 6.1/6.2/6.3/6.5。

分层约定（与 enroll_service 一致，设计方案 8.3）：
- service **不直接写 SQL** → 走 repository.feature_repo / attendance_repo
- service **不直接调 cv2** → 走 core.detector / core.recognizer
- 不 import PyQt6 → 界面自己订阅回调

识别流程（设计方案 6.2 的逐条落地）：

    取帧 → YuNet 检测 → 有人脸?
                          ├ 没有 → NO_FACE  "请进入画面"
                          └ 有   → 质量门控 G0~G5
                                     ├ 不通过 → 具体原因
                                     └ 通过   → align + feature（L2）
                                                 → gallery @ query（1:N）
                                                    ├ max < 阈值 → UNKNOWN 未识别
                                                    └ 命中 → gap 判断
                                                              ├ gap < 0.08 → uncertain 人工确认
                                                              └ ok → 该人本时段已记录?
                                                                       ├ 是 → ALREADY 已于 HH:MM 记录
                                                                       └ 否 → INSERT attendance

四个必须记住的点
================

1. **gallery 只在 `begin()` 时加载一次，之后靠 `reload_gallery()` 手动刷新**（T4-1 / T4-8）。
   每帧重建 = 帧率 25 → 3（6.6 失效模式 #4）。录入成功、人工删人后
   必须调 `reload_gallery()`，否则「刚录完的人立刻识别不到」（失效模式 #8）。

2. **时段去重靠数据库唯一索引兜底，不是应用层查一遍再插**（T4-7，6.6 失效模式 #6）。
   `attendance_repo.mark()` 用 `INSERT ... ON CONFLICT DO NOTHING`，
   `inserted=False` 就说明「本时段已经记过了」。应用层再查一次是为了
   拿到"已于 HH:MM 记录"里的那个 HH:MM，**不是**为了做判重。
   查-插之间有竞态窗口，多端共享一个库时必然踩到。

3. **四个诊断字段必须落库**（T4-6，A4-10 硬门槛）。
   `similarity / runner_up_sim / sharpness / brightness` —— 没有它们，
   M5 的失败诊断就只能靠肉眼回看录像（设计方案 6.5）。
   其中 similarity / runner_up_sim 来自 MatchResult，
   sharpness / brightness 来自本帧的质量指标（roi 上算的）。

4. **识别是每帧热路径，绝不抛异常出来**。
   任何未捕获异常都会顺着 CaptureThread 的处理回调冒出来，
   虽然 capture.py 有 try 兜底，但我们自己在 service 层就把它
   转成 code="ERR" 的结果 —— 界面能显示，日志能查到。

对外主要接口：

    svc = AttendService()                # 或 AttendService(detector=, recognizer=)
    svc.begin()                          # 连接库 + 加载 gallery
    r = svc.submit_frame(frame_bgr)      # 摄像头每帧调
    svc.mark_manual(person_id)           # 人工确认后补记（uncertain 场景）
    svc.reload_gallery()                 # 录入成功后刷新
    svc.finish()

`AttendResult` 是每帧返回，界面只看它。
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from core import quality_gate as gate  # noqa: E402
from core.detector import FaceDetector  # noqa: E402
from core.liveness import LivenessSession  # noqa: E402
from core.matcher import MatchResult, Matcher  # noqa: E402
from core.recognizer import FaceRecognizer  # noqa: E402
from repository import attendance_repo as att_repo  # noqa: E402
from repository import db as rdb  # noqa: E402


# ================================================================
# 时段
# ================================================================
def session_key_of(dt: datetime | None = None) -> str:
    """当前时段标识：`2026-10-14-AM` / `2026-10-14-PM`（A4-7）。

    分界线是 12:00。上午/下午各算一个时段，同一时段同一个人只记一次。
    """
    dt = dt or datetime.now()
    part = "AM" if dt.hour < 12 else "PM"
    return f"{dt.date().isoformat()}-{part}"


# ================================================================
# 每帧结果
# ================================================================
@dataclass
class AttendResult:
    """一帧识别 + 打卡的完整结果。界面只看这个对象。"""

    code: str = ""                # OK / ALREADY / UNKNOWN / LOW / NO_FACE /
                                  # MULTI_FACE / G0..G5 / LIVENESS / EMPTY / ERR
    message: str = ""             # 给用户看的中文
    action: str = ""              # 可执行动作
    marked: bool = False          # 本帧是否**新写入**了一条考勤

    # ── 活体（2026-10-16）────────────────────────────────────
    liveness: object = None       # LivenessState；未启用活体时恒为 None
    # ★ v2.7：本帧"**故意没要求动作**"（因为此人本时段已打卡 → 冷却/免做动作）。
    #   界面要把这句话显示出来，否则用户会以为"活体坏了"（2026-10-19 实测）。
    liveness_skipped: bool = False

    # ── 识别结果 ────────────────────────────────────────────
    person_id: int | None = None
    name: str = ""
    student_no: str = ""
    similarity: float = 0.0
    runner_up_sim: float = 0.0
    gap: float = 0.0
    confidence: str = ""          # sure / likely / borderline / none
    uncertain: bool = False       # 相似脸 → 需人工确认

    # ── 打卡 ────────────────────────────────────────────────
    session_key: str = ""
    marked_at: str = ""           # 已记录时的时间 HH:MM:SS
    attendance_id: int = -1

    # ── 诊断 ────────────────────────────────────────────────
    n_faces: int = 0
    primary_index: int = -1       # 多脸时实际用于识别的那张脸的下标（-1=未定）
    metrics: dict = field(default_factory=dict)   # 本帧质量指标
    n_gallery: int = 0
    n_persons: int = 0
    match: MatchResult | None = None              # 原始匹配结果（调试用）

    @property
    def identified(self) -> bool:
        """是否识别出了一个人（不论是否新打卡）。"""
        return self.person_id is not None


# ================================================================
# 服务
# ================================================================
class AttendService:
    """人脸识别 + 考勤打卡。

    生命周期：
        begin() → 反复 submit_frame() → finish()
    内部持有数据库连接与 Matcher（含缓存的 gallery）。
    """

    # 「免做动作」探测的限频：每 N 帧才试一次。
    # 为什么限频：这次探测要额外跑一遍「门控 + 特征 + 匹配」（≈10 ms），
    # 而它只是"能不能省掉一次动作"的优化路径 —— 每帧都跑等于白烧 10 ms。
    # 人不会一帧换一个，5 帧（≈0.2 s）的探测间隔足够。
    COURTESY_EVERY_N = 5

    def __init__(self, *, detector=None, recognizer=None, matcher=None,
                 conn=None, own_conn: bool | None = None):
        """Args:
            conn: 外部连接。传了就用它，默认不负责关闭（谁建谁关）。
            own_conn: 是否由本服务关闭连接；None → 自动（自己建就自己关）。
            matcher: 外部 Matcher（测试用）。传了则不自动 reload。
        """
        self.detector = detector or FaceDetector()
        self.recognizer = recognizer or FaceRecognizer()
        self._conn = conn
        self._own_conn = (conn is None) if own_conn is None else bool(own_conn)
        self._matcher = matcher
        self._owns_matcher = matcher is None

        self.active = False
        self._last_result = AttendResult()
        # ★ 活体（2026-10-16）：识别打卡前的防伪关卡。关闭时恒为 None，
        #   整条活体分支都不走（便于对照实验 / 排查误拦）。
        self._liveness = LivenessSession() if C.Liveness.ENABLED else None
        # ★ 打卡后的「冷却」（2026-10-16 v2.5）：刚打卡成功、仍留在镜头前的人。
        #   非 None 时不再下发新动作指令，直到镜头前换成「尚未打卡的人」。
        #   见 config.Liveness.HOLD_AFTER_MARK 与 _rearm_if_person_changed()。
        self._cool_pid: int | None = None
        # 「免做动作」探测的限频计数（见 _courtesy_skip_challenge 的 docstring）
        self._courtesy_tick = 0
        # ★ 自动刷新 gallery（2026-10-19）：data_version 快照 + 轮询计数 + 次数
        self._gallery_version: int | None = None
        self._poll_tick = 0
        self._gallery_reloads = 0
        # ★ v2.7：「重新校验活体」——强制要求一次动作，并**暂时关掉免做动作**，
        #   否则已打卡的人会被立刻放行，看起来像活体没生效。
        self._force_liveness = False
        # ★ 多帧确认（v2.9）：连续 CONFIRM_FRAMES 帧命中**同一个人**才写考勤。
        #   为什么用「帧号」判连续而不是每个 return 前手动清零：
        #     本函数有 10+ 条提前返回的路径（无人脸 / 门控 / 活体 / 拒识 / 相似脸…），
        #     手动清一定会漏一条，漏了就会"跨 10 秒累计"的假连续。
        #   用帧号后：只要中间任何一帧没走到命中，序号就断了，自动重置。
        self._frame_no = 0
        self._streak_pid: int | None = None
        self._streak_n = 0
        self._streak_frame = -1     # 上一次 +1 发生在第几帧
        # ★ 逐帧结果统计（与 enroll_service 同源的可观测性设计）：
        #   用户问「为什么一直识别不到」时，靠它才知道卡在哪一环。
        self._code_counts: dict[str, int] = {}
        # 本时段已记录的人（person_id → ts），用于「已于 HH:MM 记录」提示
        self._marked: dict[int, str] = {}

    # ------------------------------------------------------------ 属性

    @property
    def conn(self):
        return self._conn

    @property
    def matcher(self) -> Matcher | None:
        return self._matcher

    @property
    def liveness(self) -> LivenessSession | None:
        """活体会话（未启用时为 None）。"""
        return self._liveness

    @property
    def cool_pid(self) -> int | None:
        """当前处于「打卡冷却」的人（None = 未冷却，下一位需重新做动作）。"""
        return self._cool_pid

    @property
    def gallery_reloads(self) -> int:
        """本次会话里 **自动刷新 gallery** 发生了几次（界面用来提示"名单已更新"）。"""
        return self._gallery_reloads

    @property
    def session_key(self) -> str:
        return session_key_of()

    @property
    def last_result(self) -> AttendResult:
        return self._last_result

    @property
    def code_counts(self) -> dict[str, int]:
        return dict(self._code_counts)

    @property
    def total_frames(self) -> int:
        return sum(self._code_counts.values())

    @property
    def marked_count(self) -> int:
        return len(self._marked)

    def summarize(self) -> str:
        """把逐帧统计汇总成一句人话（日志用）。"""
        if not self._code_counts:
            return ""
        label = {
            "OK": "识别并打卡", "ALREADY": "本时段已记录", "UNKNOWN": "未识别",
            "CONFIRM": "多帧确认中",
            "LOW": "边界相似度", "EMPTY": "库为空", "NO_FACE": "未检出人脸",
            "MULTI_FACE": "画面中有多张脸",
            "LIVENESS": "等待活体动作",
            "G0": "光照不合格", "G1": "脸太小", "G2": "画面模糊",
            "G3": "侧脸", "G4": "面部姿态异常", "G5": "检测置信度不足",
            "ERR": "出错",
        }
        items = sorted(self._code_counts.items(), key=lambda kv: -kv[1])
        parts = [f"{label.get(c, c)} {n} 帧" for c, n in items if n > 0]
        return f"共 {self.total_frames} 帧：" + "、".join(parts)

    # ------------------------------------------------------------ 生命周期

    def begin(self) -> int:
        """连接数据库、加载 gallery。返回 gallery 特征行数。"""
        if self._conn is None:
            self._conn = rdb.connect()
        if self._matcher is None:
            self._matcher = Matcher.from_conn(self._conn)
        else:
            self._matcher.reload(self._conn)
        self.active = True
        self._code_counts = {}
        self._marked = {}
        self._cool_pid = None
        self._courtesy_tick = 0
        self._force_liveness = False
        self._frame_no = 0
        self._streak_pid = None
        self._streak_n = 0
        self._streak_frame = -1
        if self._liveness is not None:
            self._liveness.reset()
        # ★ 记住当前 data_version：之后**别的连接**（录入页 / 另一端）一提交，
        #   这个数就会变 → `_maybe_auto_reload()` 据此自动刷新名单。
        self._gallery_version = self._data_version(self._conn)
        self._poll_tick = 0
        self._gallery_reloads = 0
        self._last_result = AttendResult(
            session_key=self.session_key,
            n_gallery=self._matcher.n_features,
            n_persons=self._matcher.n_persons,
        )
        self._load_marked_today()
        return self._matcher.n_features

    def reload_gallery(self) -> int:
        """重新从数据库加载 gallery（T4-8：录入成功后调用）。

        返回当前特征行数。
        """
        if self._matcher is None:
            if self._conn is None:
                self._conn = rdb.connect()
            self._matcher = Matcher.from_conn(self._conn)
        else:
            self._matcher.reload(self._conn)
        # 手动刷新也同步版本号 —— 否则自动刷新会在下一帧立刻再做一次（白做）
        self._gallery_version = self._data_version(self._conn)
        return self._matcher.n_features

    def reset_liveness(self, *, force: bool = True) -> bool:
        """重新要求一次活体动作（给"再演示一次"用）。

        为什么需要它（2026-10-19 用户实测）：
            打卡成功后进入冷却，**同一个人**再站过来不会再被要求做动作
            （这是对的：他已打卡、不会产生新记录）。但演示 / 验收时想看一次
            活体就没有入口了，而且很容易被误认为"活体坏了"。

        Args:
            force: True 时**暂时关掉"免做动作"通道**，直到这次动作做完 ——
                   否则已打卡的人会被 `_courtesy_skip_challenge()` 立刻放行。

        Returns:
            是否真的重置（活体未启用时返回 False）。
        """
        if self._liveness is None:
            return False
        self._liveness.reset()
        self._cool_pid = None
        self._courtesy_tick = 0
        self._force_liveness = bool(force)
        return True

    # ------------------------------------------------------------ 自动刷新
    @staticmethod
    def _data_version(conn) -> int | None:
        """`PRAGMA data_version`：**别的连接**提交后 +1；自己的写入不变。

        实测：约 1 µs/次，无 IO；WAL 下同样有效。
        """
        if conn is None:
            return None
        try:
            return int(conn.execute("PRAGMA data_version").fetchone()[0])
        except Exception:
            return None

    def _maybe_auto_reload(self) -> None:
        """名单变了就自动 reload gallery（录完 / 删完不用手点「刷新名单」）。

        为什么不能每帧重建：gallery 每帧从库里读 = 帧率 25 → 3
        （设计方案 6.6 失效模式 #4）。所以只在 `data_version` 变了时才 reload。
        """
        if not C.Recognize.AUTO_RELOAD_GALLERY or self._conn is None:
            return
        self._poll_tick += 1
        n = max(1, int(C.Recognize.GALLERY_POLL_FRAMES))
        if self._poll_tick % n != 0:
            return
        v = self._data_version(self._conn)
        if v is None or self._gallery_version is None or v == self._gallery_version:
            return
        try:
            self.reload_gallery()          # 内部会同步 _gallery_version
        except Exception:
            self._gallery_version = v      # 别每帧重试同一次失败
            return
        self._gallery_reloads += 1

    def finish(self) -> None:
        self._teardown()

    def _teardown(self):
        self.active = False
        if self._own_conn and self._conn is not None:
            rdb.close(self._conn)
        self._conn = None
        self._cool_pid = None
        self._last_result = AttendResult()

    def _load_marked_today(self) -> None:
        """载入本时段已记录的人，供「已于 HH:MM 记录」提示。"""
        self._marked = {}
        if self._conn is None:
            return
        try:
            for row in att_repo.list_session(self._conn, self.session_key):
                ts = str(row["ts"])
                self._marked[int(row["person_id"])] = ts[11:19] if len(ts) >= 19 else ts
        except Exception:
            self._marked = {}

    # ------------------------------------------------------------ 采集入口

    def submit_frame(self, frame_bgr, faces=None) -> AttendResult:
        """摄像头一帧。内部完成：检测 → 门控 → 特征 → 匹配 → 打卡。

        ★ `faces` 可由调用方传入（界面已经检测过一次），**避免重复检测**。
          实测 YuNet 在 960×540 上约 21 ms —— 重复一次就是每帧白花 21 ms。
          传 None 时自己检测（本地照片 / 单元测试用）。
        """
        try:
            return self._process(frame_bgr, faces)
        except Exception as exc:  # pragma: no cover - 防御性
            r = AttendResult(code="ERR", message=f"❌ 识别出错: {exc}")
            return self._merge(r)

    # ------------------------------------------------------------ 主流程

    def _pick_primary(self, faces, frame_shape) -> int:
        """挑出「主脸」的下标 —— 人脸框面积最大（≈ 离镜头最近）的那张。

        为什么不是「有人就不认」（2026-10-15 用户反馈）：
            校门口排队打卡时，前面的人正对着镜头，后面的人难免在画面里
            露出一点脸。原实现一检测到 ≥2 张脸就整帧返回 MULTI_FACE，
            结果**该打卡的人反而进不去**。主脸（面积最大者）通常就是
            主动凑到镜头前的那一位。

        面积几乎相同（相差 <10%）时，退而取更靠近画面中心的那个 ——
        中心位置更符合「正在排队打卡的人」。
        """
        H, W = frame_shape[:2]
        cx, cy = W / 2.0, H / 2.0
        best_i, best_area, best_dist = 0, -1.0, float("inf")
        for i, row in enumerate(faces):
            _bx, _by, bw, bh = self.detector.bbox_of(row)
            area = float(bw) * float(bh)
            fx, fy = float(_bx) + float(bw) / 2.0, float(_by) + float(bh) / 2.0
            dist = math.hypot(fx - cx, fy - cy)
            if area > best_area * 1.10:
                # 明显更大 → 直接换（离镜头更近，谁是主体很清楚）
                best_i, best_area, best_dist = i, area, dist
            elif area >= best_area * 0.90 and dist < best_dist:
                # 大小相近 → 谁更靠画面中心就选谁
                best_i, best_area, best_dist = i, area, dist
        return best_i

    def _courtesy_skip_challenge(self, r: AttendResult, frame_bgr, lm, row,
                                 bw: float, score: float) -> bool:
        """「本时段已打卡的人」免做动作 —— True 表示已写出 ALREADY 结果。

        为什么可以免：
            活体保护的唯一资产是「新写一条考勤」。已记录过的人不会产生新记录
            （时段唯一索引兜底），在他身上做动作收益为零，只会让人以为
            "识别好了还要重做"（用户实测反馈）。
        为什么安全：
            一旦镜头前换成**尚未打卡的人**，冷却的换人检测
            （`_rearm_if_person_changed`）会立刻 reset 重新出题 ——
            所以免动作不会被拿去替别人打卡。
        为什么要限频 / 要过门控：
            本探测要额外跑「门控 + 特征 + 匹配」（≈10 ms），故每
            `COURTESY_EVERY_N` 帧才试一次；且只在画面**已正过来**（门控通过）
            时才判断 —— 用户正在转头做动作时不打扰。
        """
        if not C.Liveness.HOLD_AFTER_MARK:        # 开关关掉 → 回到"每次都要做动作"
            return False
        if self._force_liveness:                  # 用户点了「重新校验活体」→ 不许放行
            return False
        if not self._marked:                      # 本时段还没人打卡 → 谁都要做动作
            return False
        self._courtesy_tick += 1
        if self._courtesy_tick % self.COURTESY_EVERY_N != 1:
            return False
        if self._matcher is None or self._matcher.empty:
            return False
        try:
            roi = self.detector.crop(frame_bgr, row)
            gr = gate.evaluate(roi, lm, bw, score)
            if not gr.ok:
                return False
            feat = self.recognizer.feature(frame_bgr, lm)
            mr = self._matcher.match(feat)
        except Exception:                          # 热路径：任何异常都当"探测失败"
            return False
        if not mr.matched or mr.person_id is None:
            return False
        pid = int(mr.person_id)
        if pid not in self._marked:                # 不是已打卡的人 → 老老实实做动作
            return False
        # ★ 已记录过 → 免动作：直接告知，并进入冷却（后续帧走快路径）
        self._liveness.grant_pass("本时段已记录，无需再做动作")
        self._cool_pid = pid
        self._fill_already(r, mr)
        return True

    def _rearm_if_person_changed(self, r: AttendResult, mr: MatchResult) -> bool:
        """冷却期内镜头前「换人」→ 重新下发动活指令。

        冷却期里活体是"已通过"状态。若不做这一步，「A 做完动作打卡成功、
        B 凑上来」就能让 B 白蹭一次 —— 所以这里用匹配结果查身份。

        Returns:
            True 表示本帧已改成 LIVENESS（调用方直接返回，不写考勤）。
        """
        if self._liveness is None or self._cool_pid is None:
            return False
        pid = int(mr.person_id)
        if pid == self._cool_pid:
            return False                           # 还是刚打卡的那位 → 继续冷却
        if pid in self._marked:
            # 也是本时段已记录过的人（两位已打卡的同学同框）→ 同样不必做动作，
            # 只是把冷却对象换成当前这位。
            self._cool_pid = pid
            return False
        # 镜头前是一个「尚未打卡」的人 → 他必须自己做一遍动作
        self._liveness.reset()
        self._cool_pid = None
        st = self._liveness.state
        r.liveness = st
        r.code = "LIVENESS"
        r.message = f"🧬 {st.hint}"
        r.action = "请按提示完成动作，通过后即可打卡"
        return True

    def _fill_already(self, r: AttendResult, mr: MatchResult) -> AttendResult:
        """把结果填成「本时段已记录」（不写库）—— 打卡与免动作两条路共用。"""
        # ★ 本帧之所以没要求做动作，是因为"此人已打卡 → 冷却中"。
        #   界面必须把这句话说出来，否则用户会以为活体没生效（问题 16）。
        r.liveness_skipped = (self._liveness is not None
                              and self._cool_pid is not None)
        r.person_id = mr.person_id
        r.name = mr.name
        r.student_no = mr.student_no
        r.similarity = mr.similarity
        r.runner_up_sim = mr.runner_up_sim
        r.gap = mr.gap
        r.confidence = mr.confidence
        r.match = mr
        ts = self._marked.get(int(mr.person_id), "")
        r.code = "ALREADY"
        r.marked_at = ts
        r.message = (f"ℹ️ {mr.name} 本时段已于 {ts} 记录" if ts
                     else f"ℹ️ {mr.name} 本时段已记录")
        return r

    def _process(self, frame_bgr, faces=None) -> AttendResult:
        r = AttendResult()

        # ★ 帧号自增（v2.9）：多帧确认靠它判断"是否连续"。
        #   放在最前面，连"服务未开始 / 空帧"这类提前返回也会让序号前进，
        #   从而把 streak 打断 —— 这正是我们要的语义。
        self._frame_no += 1

        if not self.active or self._conn is None:
            r.code = "ERR"
            r.message = "❌ 未开始识别"
            return self._merge(r)

        r.session_key = self.session_key
        # ── 0. 名单变了吗？（录完 / 删完 → 自动刷新，用户不用手点「刷新名单」）
        self._maybe_auto_reload()
        if self._matcher is not None:
            r.n_gallery = self._matcher.n_features
            r.n_persons = self._matcher.n_persons

        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            r.code = "ERR"
            r.message = "❌ 空帧"
            return self._merge(r)

        # ── 1. 检测（调用方已给就复用，省一次 ~21 ms 的 YuNet）──────
        if faces is None:
            faces = self.detector.detect(frame_bgr)
        n = 0 if faces is None else len(faces)
        r.n_faces = n

        if n == 0:
            r.code = "NO_FACE"
            r.message = "请进入画面"
            r.action = "让脸完整出现在画面中央"
            return self._merge(r)

        # ★ 多脸：不再整帧放弃，而是挑「主脸」（离镜头最近）来识别。
        #   校门口排队时，后面的人难免在画面边缘露出一部分脸；
        #   如果一检测到第二张脸就拒绝，前面正在打卡的人反而被卡住。
        #   主脸 = 人脸框面积最大者（面积≈到镜头的距离），
        #   面积接近时取更靠画面中心的那个。
        #   （2026-10-15 按用户反馈修改；原实现为 `if n >= 2: return MULTI_FACE`）
        if n == 1:
            r.primary_index = 0
        else:
            r.primary_index = self._pick_primary(faces, frame_bgr.shape)
        row = faces[r.primary_index]
        lm = self.detector.landmarks_of(row)
        _bx, _by, bw_i, bh_i = self.detector.bbox_of(row)
        bw, bh = float(bw_i), float(bh_i)
        score = self.detector.score_of(row)

        # ── 1.5 活体门（2026-10-16，防照片 / 视频翻拍）──────────────
        #   放在质量门控**之前**：做「转头」动作时鼻偏必然超过 G4 上限
        #   （NOSE_OFFSET_MAX=0.2），先跑门控会把正在配合的用户拦掉。
        #   活体只看关键点的时序变化，通过后用户回正脸再走 G0~G5。
        if self._liveness is not None:
            # ★ 打卡冷却（2026-10-16 v2.5）：刚打卡成功的人还在镜头前时，
            #   先刷新通过有效期 —— 否则 PASS_TTL 一到又会弹出一道新指令，
            #   用户会以为"识别好了还要重做"（实测反馈）。
            if self._cool_pid is not None:
                self._liveness.refresh_pass()
            st = self._liveness.update(lm, bw, bh)
            r.liveness = st
            if st.passed:
                # 「重新校验活体」的强制标记，用不上了就清掉
                self._force_liveness = False
            if not st.passed:
                # ★ 免做动作通道（2026-10-16 v2.5）：**本时段已打过卡的人**
                #   不会产生新记录，做动作没有收益 —— 直接告知"已记录"。
                #   （用户实测：「识别好了不要又弹指令」。）
                if self._courtesy_skip_challenge(r, frame_bgr, lm, row, bw, score):
                    return self._merge(r)
                r.code = "LIVENESS"
                r.message = f"🧬 {st.hint}"
                r.action = "请按提示完成动作，通过后即可打卡"
                return self._merge(r)

        # ── 2. 质量门控 G0~G5 ────────────────────────────────────
        roi = self.detector.crop(frame_bgr, row)
        gr = gate.evaluate(roi, lm, bw, score)
        r.metrics = gr.metrics or {}
        if not gr.ok:
            r.code = gr.code
            r.message = f"❌ {gr.reason}"
            r.action = gr.action
            return self._merge(r)

        # ── 3. 特征（对齐 + SFace + L2）─────────────────────────
        try:
            feat = self.recognizer.feature(frame_bgr, lm)
        except Exception as exc:
            r.code = "ERR"
            r.message = f"❌ 特征提取失败: {exc}"
            return self._merge(r)

        # ── 4. 1:N 匹配（T4-1~T4-4）─────────────────────────────
        if self._matcher is None or self._matcher.empty:
            r.code = "EMPTY"
            r.message = "❌ 库里还没有样本，请先到「② 录入」录一个人"
            return self._merge(r)

        mr = self._matcher.match(feat)
        r.match = mr
        r.similarity = mr.similarity
        r.runner_up_sim = mr.runner_up_sim
        r.gap = mr.gap
        r.confidence = mr.confidence
        r.uncertain = mr.uncertain
        r.n_persons = mr.n_persons

        # 拒识分支（T4-3 / A4-3 / A4-4）
        if not mr.matched:
            r.code = "UNKNOWN"
            r.message = mr.message or "❌ 未识别"
            r.action = "请正对摄像头，或先到「② 录入」登记"
            return self._merge(r)

        # ── 4.5 冷却期「换人」检测（2026-10-16 v2.5）─────────────
        #   冷却期内活体是"已通过"状态，若不做这一步，A 做完动作打卡成功后
        #   换个没打卡的人凑上来就能白蹭一次。所以这里用匹配结果查身份：
        #   换成「尚未打卡的人」→ 立刻重新出题（他要自己做一遍动作）。
        if self._rearm_if_person_changed(r, mr):
            return self._merge(r)

        r.person_id = mr.person_id
        r.name = mr.name
        r.student_no = mr.student_no

        # ── 5. 相似脸 → 不自动打卡，等人工确认（T4-4 / A4-11）──
        if mr.uncertain:
            r.code = "LOW" if mr.code == "LOW" else "UNKNOWN"
            # 保留识别信息（供界面显示"疑似 XXX" + 人工确认按钮），
            # 但 marked 仍为 False —— 不写库。
            r.code = "UNCERTAIN"
            r.message = mr.message or "⚠️ 相似度接近，请人工确认"
            r.action = "确认是本人 → 点「确认为本人并补记」"
            return self._merge(r)

        # ── 5.5 多帧确认（v2.9）──────────────────────────────────
        #   连续 CONFIRM_FRAMES 帧命中**同一个人**才写考勤。
        #   为什么：单帧判定对"某一帧恰好超阈值"（抖动 / 运动模糊 / 瞬间表情）
        #   没有免疫力；要求连续命中能压掉这类偶发误判。真人站在镜头前本来
        #   就是连续的（30fps 下 N=2 只多等 67ms，用户无感）。
        #
        #   ★ 已打卡的人不做确认：他不会再产生新记录，让他多等一帧纯属浪费，
        #     而且会让「刚打完卡的人」在状态栏闪一下"确认中"，看起来像卡了。
        #
        #   诚实边界：它挡的是**偶发单帧误判**，挡不住"一个长得真像的陌生人"
        #     —— 那种人每一帧都像，多帧确认拦不住，只能靠阈值和特征模型。
        need = int(C.Recognize.CONFIRM_FRAMES)
        if need > 1 and int(mr.person_id) not in self._marked:
            pid = int(mr.person_id)
            contiguous = (self._streak_frame == self._frame_no - 1)
            if pid == self._streak_pid and contiguous:
                self._streak_n += 1
            else:
                self._streak_pid, self._streak_n = pid, 1
            self._streak_frame = self._frame_no
            if self._streak_n < need:
                r.code = "CONFIRM"
                r.message = f"👀 正在确认…（{self._streak_n}/{need}）"
                r.action = "保持正对镜头，不用动"
                return self._merge(r)

        # ── 6. 写考勤（T4-6 / T4-7，A4-5~A4-10）────────────────
        return self._mark(r, mr)

    # ------------------------------------------------------------ 打卡

    def _mark(self, r: AttendResult, mr: MatchResult) -> AttendResult:
        """写一条考勤（或发现已记录）。"""
        sk = self.session_key
        r.session_key = sk

        # 四个诊断字段（A4-10）：similarity / runner_up_sim 来自匹配，
        # sharpness / brightness 来自本帧质量指标。
        sharp = _num(r.metrics.get("sharpness"))
        bright = _num(r.metrics.get("brightness"))

        try:
            with rdb.transaction(self._conn):
                aid, inserted = att_repo.mark(
                    self._conn, int(mr.person_id), sk,
                    method="face",
                    similarity=mr.similarity,
                    runner_up_sim=mr.runner_up_sim,
                    sharpness=sharp,
                    brightness=bright,
                    commit=False,
                )
        except Exception as exc:
            r.code = "ERR"
            r.message = f"❌ 写考勤失败: {exc}"
            return self._merge(r)

        r.attendance_id = aid
        if inserted:
            ts = datetime.now().strftime("%H:%M:%S")
            self._marked[int(mr.person_id)] = ts
            # ★ 一次成功打卡 = 消耗掉这次活体通过。
            #   v2.5（2026-10-16）改法：**不再立刻重新出题** —— 那会让用户
            #   看到"刚识别成功又弹指令"。改为进入「冷却」：同一个人留在
            #   镜头前时不再要求动作；一旦镜头前换成**尚未打卡的人**，
            #   `_rearm_if_person_changed()` 会立刻重新出题。
            #   安全性等价：reset 的时机从"打卡那一刻"推迟到"换人那一刻"。
            if self._liveness is not None:
                if C.Liveness.HOLD_AFTER_MARK:
                    self._cool_pid = int(mr.person_id)
                else:
                    self._liveness.reset()
            r.marked = True
            r.marked_at = ts
            r.code = "OK"
            conf = {"sure": "确定", "likely": "大概率", "borderline": "边界"}.get(
                mr.confidence, "")
            r.message = f"✅ {mr.name} 打卡成功（相似度 {mr.similarity:.2f}"
            if conf:
                r.message += f"·{conf}"
            r.message += "）"
            if mr.confidence == "borderline":
                r.action = f"相似度偏低（{mr.similarity:.2f}），建议留意"
            return self._merge(r)

        # 已记录（靠唯一索引兜底判出来的）→ 提示时间
        return self._merge(self._fill_already(r, mr))

    def mark_manual(self, person_id: int) -> AttendResult:
        """人工确认为本人后补记一次（uncertain 场景）。

        A4-11 的兜底出口：相似脸时界面提示人工确认，
        人确认后调这个 —— 不重复走匹配，直接用给定的 person_id 写库。
        """
        r = AttendResult(session_key=self.session_key)
        if self._conn is None:
            r.code = "ERR"
            r.message = "❌ 未开始识别"
            return self._merge(r)

        info = None
        try:
            from repository import person_repo
            info = person_repo.get_by_id(self._conn, int(person_id))
        except Exception:
            info = None

        name = (info["name"] if info else "") or ""
        try:
            with rdb.transaction(self._conn):
                aid, inserted = att_repo.mark(
                    self._conn, int(person_id), self.session_key,
                    method="manual", commit=False)
        except Exception as exc:
            r.code = "ERR"
            r.message = f"❌ 补记失败: {exc}"
            return self._merge(r)

        r.person_id = int(person_id)
        r.name = name
        r.attendance_id = aid
        if inserted:
            ts = datetime.now().strftime("%H:%M:%S")
            self._marked[int(person_id)] = ts
            r.marked = True
            r.marked_at = ts
            r.code = "OK"
            r.message = f"✅ 已人工补记 {name}"
        else:
            ts = self._marked.get(int(person_id), "")
            r.code = "ALREADY"
            r.marked_at = ts
            r.message = f"ℹ️ {name} 本时段已记录"
        return self._merge(r)

    # ------------------------------------------------------------ 内部

    def _merge(self, r: AttendResult) -> AttendResult:
        """累计逐帧统计并落为 last_result。"""
        if r.code:
            self._code_counts[r.code] = self._code_counts.get(r.code, 0) + 1
        self._last_result = r
        return r


def _num(v):
    """把指标转成 float（None → None）。"""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
