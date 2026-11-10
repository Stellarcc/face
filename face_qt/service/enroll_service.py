"""service.enroll_service —— M3 人脸录入的业务流程。

设计依据：实施方案 T3-5~T3-12、设计方案 5.2/5.3/5.4/5.5。

分层约定（设计方案 8.3）：
- service **不直接写 SQL** → 全部走 repository.*
- service **不直接调 cv2** → 全部走 core.detector / core.recognizer
  唯一例外：写图落盘（`cv2.imencode`/`imwrite`）与读本地照片，
  这是「文件 IO 而非算法」，且中文路径要靠 `imencode` 绕开，所以放在 service。
- 不 import PyQt6 → 界面自己订阅回调

核心设计决策（都在文档里有依据）：

1. **采集即入库**（T3-7，不是攒到最后统一入库）
   每成功一帧就立刻 INSERT。好处：内存有界（不用缓存 5 张 112×112+原图）、
   实时去重（下一帧能立刻和刚存的比）、跨指令自然累积、
   中途退出不留半成品。代价：失败要清理，用事务包住。

2. **双重保险**（T3-6，设计方案 5.4）
   去重阈值 0.92 + 每组配额（3/1/1）。只靠配额，用户不动也能存满 5 张；
   只靠阈值，用户转个角度可能攒出 30 张近似样本。两个都要。

3. **指令驱动**（T3-5，设计方案 5.3）
   不是"随便拍 5 张"，而是按 3 条指令采集，覆盖 yaw 正向/反向，
   保证 gallery 里的样本姿态有变化 —— 这是识别率的关键。

4. **相对路径存图**（T3-9，设计方案 5.5）
   DB 里存 `{student_no}/xxx.jpg`，绝对路径由 photo_repo 拼。

对外主要接口：
    svc = EnrollService()
    svc.begin(student_no, name, dept)      # 开始一次录入
    r = svc.submit_frame(frame_bgr)        # 摄像头每帧调
    r = svc.submit_image_file(path)        # 本地照片
    svc.finish() / svc.abort()

`SubmitResult` 是每帧的返回，界面据此刷新。
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from core import quality_gate as gate  # noqa: E402
from core.detector import FaceDetector  # noqa: E402
from core.recognizer import FaceRecognizer, l2_normalize  # noqa: E402
from repository import db as rdb  # noqa: E402
from repository import feature_repo, person_repo, photo_repo  # noqa: E402


# ================================================================
# 姿态引导（★ 2026-10-15 起：由「指令驱动」改为「动态采集 + 软引导」）
# ================================================================
# 为什么改（用户实机反馈）：
#   原设计把 5 张样本拆成 3 组（正对 3 / 左转 1 / 右转 1），每组有**硬配额**，
#   本组满了就返回 GROUP_FULL，停下来等用户点「下一条」。实机问题很大：
#     1. 用户正对镜头不动，系统会「自动收 3 张」，然后卡住等点下一组 ——
#        用户误以为「已经录完」，直接去录下一个人；
#     2. 更要命的是：录下一个人的时候，**上一个 person 的采集服务还在跑**
#        （旧界面「停止」只停摄像头、不结束录入），于是第二个人的脸
#        被存进了第一个人的库里。
#
#   现在改为：**连续动态采集，凑满 MAX_SAMPLES(5) 张就自动停**。
#   姿态不再强制分组，改为**软引导** —— 只提示「可以转一下头」，
#   任何姿态都接受、不阻塞。角度多样性对识别率确实重要（侧脸打卡时
#   正面样本容易认不出），但用「提示」而不是「拦人」来达成。
# ================================================================
@dataclass(frozen=True)
class PoseGuide:
    bucket: str          # front / left / right
    text: str            # 引导文案（界面展示）
    hint: str            # 副提示

POSE_GUIDES: list[PoseGuide] = [
    PoseGuide("front", "请正对摄像头，保持自然表情", "正面样本越清晰越好"),
    PoseGuide("left", "把脸稍微转向一侧（约 15°）", "保持一下，别动太快"),
    PoseGuide("right", "把脸转向另一侧（约 15°）", "两侧都有样本，侧脸也认得出"),
]

# 鼻偏（带符号，相对脸宽）的判定分界（2026-10-16 v2.4 重做）。
#
#   |yaw| ≤ FRONT_RATIO              → front（正脸）
#   |yaw| ≥ SIDE_RATIO               → left / right（侧面）
#   FRONT_RATIO < |yaw| < SIDE_RATIO → **过渡带（不入库）**
#
# ★ 为什么要过渡带：不设的话，"用户转头过程中路过"的那几帧会被当成侧脸样本存下来，
#   样本姿态就不干净了。
# ★ 为什么门槛从 0.05 提到 0.12：0.05 太松，头稍微偏一点就算"侧脸"，
#   "必须采到左右脸"这条规则会**形同虚设**。
# ★ 上限来自门控 G4 的 NOSE_OFFSET_MAX(0.2) → **有效侧面窗口 = [0.12, 0.2]**。
FRONT_RATIO = C.Quality.FRONT_YAW_MAX      # 0.06
SIDE_RATIO = C.Quality.SIDE_YAW_MIN        # 0.12

TOTAL_QUOTA = C.Recognize.MAX_SAMPLES      # = 5，样本上限即采集目标

# 姿态配额（v2.4 定死）：正脸 3 + 左 1 + 右 1
POSE_QUOTA: dict[str, int] = dict(C.Recognize.POSE_QUOTA)

# 姿态桶 → 中文（界面/文案用）
POSE_LABEL = {"front": "正脸", "left": "左侧脸", "right": "右侧脸"}
POSE_ORDER = ("front", "left", "right")


# ================================================================
# 每帧结果
# ================================================================
@dataclass
class SubmitResult:
    """一帧提交后的结果。界面只看这个对象。

    ★ 2026-10-15 改版：去掉了「指令/分组」概念（instr_* / group_full），
      改为「动态采集进度 + 姿态软引导」。
    """
    accepted: bool = False        # 本帧是否入库成功
    code: str = ""                # OK / DUP / G0..G5 / NO_FACE / MULTI_FACE / FULL / ERR
    message: str = ""             # 给用户看的中文
    action: str = ""              # 可执行动作（门控失败时）
    # 进度（只有总数概念，没有分组）
    total_done: int = 0           # 已存样本数
    total_quota: int = TOTAL_QUOTA
    # ★ 姿态软引导（只提示，不阻断）
    pose_now: str = ""            # 本帧归入的姿态 front/left/right
    pose_hint: str = ""           # 下一步姿态建议文案
    pose_counts: dict = field(default_factory=dict)   # {"front":2,"left":1,"right":0}
    pose_covered: bool = False    # 正面+两侧是否都采到了（各 ≥1）
    # ★ v2.4 姿态配额：各桶还差几张，例如 {"front": 2, "left": 0, "right": 1}
    pose_missing: dict = field(default_factory=dict)
    # 诊断
    n_faces: int = 0
    metrics: dict = field(default_factory=dict)
    duplicated: bool = False      # 本帧是被去重丢掉的
    all_done: bool = False        # 样本已达上限，采集完成

    @property
    def progress_text(self) -> str:
        return f"已保存 {self.total_done}/{self.total_quota}"

    @property
    def pose_text(self) -> str:
        """姿态覆盖的人话描述，例如「正面 2 · 侧向 1」。"""
        c = self.pose_counts or {}
        front = int(c.get("front", 0))
        side = int(c.get("left", 0)) + int(c.get("right", 0))
        return f"正面 {front} · 侧向 {side}"


# ================================================================
# 服务
# ================================================================
class EnrollService:
    """人脸录入业务流程。

    生命周期：
        begin() → 反复 submit_*() → finish()（或 abort()）
    内部持有数据库连接，begin/abort/finish 里负责开关。
    """

    def __init__(self, *, detector=None, recognizer=None,
                 conn=None, own_conn: bool | None = None, save_photos: bool = True):
        """Args:
            conn: 外部连接。传了就用它，并且**默认不负责关闭**（谁建谁关）。
            own_conn: 是否由本服务负责关闭连接。
                      None → 自动判断：conn 为 None（自己建）则 True，否则 False。
        """
        self.detector = detector or FaceDetector()
        self.recognizer = recognizer or FaceRecognizer()
        self._conn = conn
        # ★ 外部传入的连接默认不关 —— 否则调用方拿回连接后一用就撞
        #   "Cannot operate on a closed database"
        self._own_conn = (conn is None) if own_conn is None else bool(own_conn)
        self.save_photos = save_photos
        # ★ v2.6：镜像预览开关（默认开）。只影响**提示文案的左右方向** ——
        #   姿态判定本身用画面坐标，不受影响。见 `next_pose_hint()`。
        self.mirror_preview: bool = True

        # 本次录入状态
        self.active = False
        self.student_no = ""
        self.name = ""
        self.dept = ""
        self.person_id: int | None = None
        self._created = False          # 该 person 是否本次会话新建（放弃时清空壳用）
        # ★ 姿态覆盖统计（配额判定用）：{"front": n, "left": n, "right": n}
        self._pose_counts: dict[str, int] = {"front": 0, "left": 0, "right": 0}
        # ★ v2.4：本次会话**新增**的记录 id —— 「放弃录入」只回滚这些，
        #   不会误删该人原有的样本（回滚语义见 abort_rollback）。
        self._new_feature_ids: list[int] = []
        self._new_photo_ids: list[int] = []
        self._new_photo_paths: list[str] = []
        self._last_result = SubmitResult()
        self._photo_seq = 0
        # ★ 本次录入的逐帧拦截统计（诊断用）：
        #   {code: 帧数}，例如 {"G5": 120, "DUP": 15, "NO_FACE": 8, "OK": 5}
        #   用户遇到「一张都没录进去」时，靠它才能知道到底被谁拦下 ——
        #   否则界面每帧刷新的提示一闪而过，事后无从追查。
        self._code_counts: dict[str, int] = {}

    # ------------------------------------------------------------ 属性

    @property
    def conn(self):
        return self._conn

    @property
    def code_counts(self) -> dict[str, int]:
        """本次录入每类结果的帧数统计（副本，避免外部改动内部状态）。"""
        return dict(self._code_counts)

    @property
    def total_frames(self) -> int:
        """本次录入一共提交过多少帧。"""
        return sum(self._code_counts.values())

    def summarize_rejections(self) -> str:
        """把拦截统计汇总成一句人话（界面弹窗 / 日志用）。

        返回形如：
            「共 143 帧：检测置信度不足 120 帧、未检出人脸 15 帧、重复 8 帧」
        无数据时返回空串。
        """
        if not self._code_counts:
            return ""
        # code → 人话（与 describe_result 的门控文案同源）
        label = {
            "OK": "已保存",
            "DUP": "与已有样本重复",
            "NO_FACE": "未检出人脸",
            "MULTI_FACE": "画面中有多张脸",
            "G0": "光照不合格",
            "G1": "脸太小",
            "G2": "画面模糊",
            "G3": "侧脸",
            "G4": "面部姿态异常",
            "G5": "检测置信度不足",
            "FULL": "样本已达上限",
            "POSE": "姿态过渡中（未采）",
            "POSE_FULL": "该姿态已采满",
            "LEGACY": "旧样本占满（需重采）",
            "ERR": "出错",
        }
        # 按帧数从多到少排，让「主因」排在最前面
        items = sorted(self._code_counts.items(), key=lambda kv: -kv[1])
        parts = [f"{label.get(c, c)} {n} 帧" for c, n in items if n > 0]
        return f"共 {self.total_frames} 帧：" + "、".join(parts)

    @property
    def total_saved(self) -> int:
        """当前 person 在库里的样本总数（跨指令累积）。"""
        if self._conn is None or self.person_id is None:
            return 0
        return feature_repo.count(self._conn, self.person_id)

    @property
    def pose_counts(self) -> dict:
        """姿态覆盖统计（副本，避免外部改动内部状态）。"""
        return dict(self._pose_counts)

    @property
    def pose_covered(self) -> bool:
        """正面 + 两侧是否都采到了（各至少 1 张）。

        只用于**软引导**文案 —— 没覆盖也不阻止采集，
        只是提醒用户「再转一下头样本更有用」。
        """
        c = self._pose_counts
        return (c.get("front", 0) > 0 and c.get("left", 0) > 0
                and c.get("right", 0) > 0)

    @property
    def pose_missing(self) -> dict:
        """各姿态桶还差几张（v2.4 配额）：{"front": 2, "left": 0, "right": 1}。"""
        return {p: max(0, int(POSE_QUOTA.get(p, 0)) - int(self._pose_counts.get(p, 0)))
                for p in POSE_ORDER}

    @property
    def pose_complete(self) -> bool:
        """姿态配额是否全部满足 —— **这就是「录入完成」的判定条件**（v2.4）。"""
        return all(int(self._pose_counts.get(p, 0)) >= int(POSE_QUOTA.get(p, 0))
                   for p in POSE_ORDER)

    def missing_text(self) -> str:
        """「还缺」人话清单：`正脸×2、左侧脸`；配额齐了返回 `无`。"""
        miss = self.pose_missing
        parts = []
        for p in POSE_ORDER:
            n = miss.get(p, 0)
            if n > 0:
                parts.append(f"{POSE_LABEL[p]}×{n}" if n > 1 else POSE_LABEL[p])
        return "、".join(parts) if parts else "无"

    @property
    def new_saved(self) -> int:
        """本次会话**新增**了几张样本（「放弃本次录入」会回滚这些）。"""
        return len(self._new_feature_ids)

    def next_pose_hint(self) -> str:
        """下一步该怎么转 —— 按**还缺的配额**给指令（v2.6）。

        为什么不用 `suggest_pose()`：那个只判「有没有」，而配额是「够不够」——
        正脸还差 2 张时它不会提示，用户就会一直正对镜头空等。

        ★ 左右方向随镜像：判定用**画面坐标**，开镜像时"画面左"= 用户左；
          关镜像（真实视角）时左右对调，提示必须跟着反过来 ——
          否则用户照着提示转，采到的会是另一侧，永远凑不满。
        """
        for p in POSE_ORDER:
            n = int(self.pose_missing.get(p, 0))
            if n <= 0:
                continue
            if p == "front":
                return f"请正对摄像头，保持自然表情（还差 {n} 张正脸）"
            left_bucket = (p == "left")
            user_left = left_bucket if self.mirror_preview else (not left_bucket)
            return ("请向左转头 ←（约 15°）" if user_left
                    else "请向右转头 →（约 15°）")
        return "✅ 已采满，可点「完成录入」"

    def suggest_pose(self) -> PoseGuide:
        """给出「还缺哪种姿态」的软引导。三向都覆盖后回到「正面」提示。"""
        c = self._pose_counts
        if c.get("front", 0) < 1:
            return POSE_GUIDES[0]
        if c.get("left", 0) < 1:
            return POSE_GUIDES[1]
        if c.get("right", 0) < 1:
            return POSE_GUIDES[2]
        return POSE_GUIDES[0]      # 三向齐了 → 提示继续正对即可

    @property
    def last_result(self) -> SubmitResult:
        return self._last_result

    # ------------------------------------------------------------ 生命周期

    def begin(self, student_no: str, name: str, dept: str = "") -> tuple[int, bool]:
        """开始录入。返回 (person_id, 是否新建)。

        A3-18：学号已存在 → 追加模式（不覆盖已有样本），由调用方决定是否提示。
        A3-8：同一学号能追加样本、不覆盖。
        """
        student_no = (student_no or "").strip()
        name = (name or "").strip()
        if not student_no:
            raise ValueError("学号不能为空")
        if not name:
            raise ValueError("姓名不能为空")

        if self._conn is None:
            self._conn = rdb.connect()

        pid, created = person_repo.get_or_create(
            self._conn, student_no, name, dept)

        self.active = True
        self.student_no = student_no
        self.name = name
        self.dept = dept or ""
        self.person_id = pid
        self._created = bool(created)
        # ★ v2.4：姿态计数**从库里读** —— 这样"续采"（该生已有若干张）时
        #   配额判定才正确，而不是永远从 0 开始。
        self._pose_counts = {"front": 0, "left": 0, "right": 0}
        try:
            pc = feature_repo.pose_counts(self._conn, pid)
            for k in POSE_ORDER:
                self._pose_counts[k] = int(pc.get(k, 0))
        except Exception:
            pass
        self._new_feature_ids = []
        self._new_photo_ids = []
        self._new_photo_paths = []
        self._photo_seq = 0
        self._code_counts = {}
        self._last_result = self.fresh_result()
        return pid, created

    def finish(self) -> bool:
        """正常结束。若总样本为 0，退回清理已建的 person（避免留空壳）。"""
        if not self.active:
            return False
        kept = self.total_saved
        if kept == 0 and self.person_id is not None:
            # 一张都没录进去 → 删掉刚建的空 person，保持库干净
            try:
                person_repo.delete_person(self._conn, self.student_no)
            except Exception as exc:
                if C.DEBUG:
                    print(f"[enroll] 清理空 person 失败: {exc}")
        ok = kept > 0
        self._teardown()
        return ok

    def abort(self) -> None:
        """中途取消。已经成功入库的样本**保留**（采集即入库的固有语义），
        只关连接、清状态。"""
        self._teardown()

    def abort_rollback(self) -> int:
        """「放弃本次录入」：**回滚本次会话新增**的样本（v2.4）。

        为什么是"回滚新增"而不是"清空该人全部"：
            该人可能**原本就有样本**（重录场景），清空会把老的也一起删掉。
            回滚新增的效果正好是：
              · 新人（原本 0 张）→ 回到 0 张（即"删除重录"）
              · 老人重录 → 回到原有样本，不会误删

        做的事：删掉本次新增的 `face_feature` 行 + `face_photo` 行；
        照片**文件**移动到 `face_data/_deleted/<时间戳>_rollback/`（可恢复，不是真删）。

        Returns:
            被回滚的样本条数。
        """
        n = len(self._new_feature_ids)
        if self._conn is not None and (self._new_feature_ids or self._new_photo_ids):
            try:
                with rdb.transaction(self._conn):
                    for fid in self._new_feature_ids:
                        feature_repo.delete_feature(self._conn, fid, commit=False)
                    for pid_ in self._new_photo_ids:
                        photo_repo.delete_by_id(self._conn, pid_, commit=False)
                self._backup_new_photos()
            except Exception as exc:
                if C.DEBUG:
                    print(f"[enroll] 回滚失败: {exc}")

        # 本次新建的人、回滚后一张不剩 → 连空壳档案一起清掉（与 finish() 同语义），
        # 免得名单里留一行 0 样本的"幽灵学生"。
        if (self._created and self.person_id is not None and self._conn is not None):
            try:
                if feature_repo.count(self._conn, self.person_id) == 0:
                    person_repo.delete_person(self._conn, self.student_no)
            except Exception as exc:
                if C.DEBUG:
                    print(f"[enroll] 清理空 person 失败: {exc}")

        self._teardown()
        return n

    def _backup_new_photos(self) -> None:
        """把本次新增的照片文件移到 `_deleted/<时间戳>_rollback/`（可恢复）。"""
        if not self._new_photo_paths:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = Path(C.PHOTOS_DIR).parent / "_deleted" / f"{stamp}_rollback"
        for rel in self._new_photo_paths:
            src = Path(C.PHOTOS_DIR) / rel
            if not src.exists():
                continue
            dst = root / rel
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            except Exception:
                pass

    def _teardown(self):
        self.active = False
        if self._own_conn:
            rdb.close(self._conn)
        self._conn = None
        self.person_id = None
        self._pose_counts = {"front": 0, "left": 0, "right": 0}
        self._new_feature_ids = []
        self._new_photo_ids = []
        self._new_photo_paths = []

    # ------------------------------------------------------------ 采集入口

    def submit_frame(self, frame_bgr: np.ndarray, faces=None) -> SubmitResult:
        """摄像头一帧。内部完成：检测 → 门控 → 去重 → 提特征 → 入库 → 存图。

        ★ `faces` 可由调用方传入（界面已检测过一次）以避免**重复检测**。
        """
        return self._process(frame_bgr, source="camera", faces=faces)

    def submit_image_file(self, image_path) -> SubmitResult:
        """本地照片（T3-11）。用 imdecode 读，绕开中文路径。"""
        img = load_image_safe(image_path)
        if img is None:
            r = SubmitResult(code="ERR", message="❌ 图片读不出来",
                             action="请确认文件是 jpg/png")
            self._last_result = self._merge(r)
            return self._last_result
        # 本地照片的门控尺度与摄像头不同：用户提供的图通常已经是近景，
        # 不强制 FACE_WIDTH_MIN（否则高分辨率手机照反而被拒）。
        return self._process(img, source="file", relax_face_width=True)

    # ------------------------------------------------------------ 主流程

    def _process(self, frame_bgr, *, source: str,
                 relax_face_width: bool = False,
                 faces=None) -> SubmitResult:
        r = SubmitResult()

        if not self.active or self._conn is None:
            r.code = "ERR"
            r.message = "❌ 未开始录入"
            return self._merge(r)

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
            r.message = "❌ 未检测到人脸"
            r.action = "请进入画面中央"
            return self._merge(r)

        if n >= 2:
            # A3-10 多人拦截
            r.code = "MULTI_FACE"
            r.message = f"❌ 画面中有 {n} 张脸"
            r.action = "请确保只有你一个人在画面里"
            return self._merge(r)

        row = faces[0]
        lm = self.detector.landmarks_of(row)
        bx, by, bw, bh = self.detector.bbox_of(row)
        score = self.detector.score_of(row)

        # ── 2. 质量门控 G0~G5（A3-11~A3-16 硬门槛）───────────────
        roi = self.detector.crop(frame_bgr, row)
        gr = gate.evaluate(roi, lm, bw, score)
        r.metrics = gr.metrics or {}
        if not gr.ok:
            if relax_face_width and gr.code == "G1":
                # 本地照片放宽脸宽要求
                gr = gate.GateResult(True, "PASS", "质量合格", "", gr.metrics)
            else:
                r.code = gr.code
                r.message = f"❌ {gr.reason}"
                r.action = gr.action
                return self._merge(r)

        # ── 3. 姿态判定（v2.4：先算姿态 —— 过渡帧连特征都不用提，省 10ms）──
        pose = self.classify_pose(lm, bw)
        if pose == self.POSE_TRANSITION:
            # 过渡带 = 正在转向的中间态：不入库，避免"路过"的半侧帧污染样本
            r.code = "POSE"
            r.message = "↻ 正在转向…请稳住这个角度"
            r.action = "保持 1 秒，等系统确认"
            self._refresh_progress(r)
            return self._merge(r)
        r.pose_now = pose

        # ── 4. 配额 / 完成判定（v2.4：完成 = 三个桶都达配额）─────────
        done = feature_repo.count(self._conn, self.person_id)

        if self.pose_complete:
            r.code = "FULL"
            r.message = (f"✅ 已采满：正脸 {POSE_QUOTA['front']} + "
                         f"左 {POSE_QUOTA['left']} + 右 {POSE_QUOTA['right']}")
            r.action = "可点「完成录入」"
            r.all_done = True
            self._refresh_progress(r)
            return self._merge(r)

        if done >= C.Recognize.MAX_SAMPLES:
            # 总数满了、但姿态没覆盖 → 库里是 v2.4 之前的"旧样本"（pose=NULL），
            # 没法按新配比补齐（再存就超上限了）。
            r.code = "LEGACY"
            r.message = (f"⚠️ 该生已有 {done} 张旧样本（未标注姿态），"
                         "无法按新配比补齐")
            r.action = ("如需按「正脸3 + 左1 + 右1」重采，"
                        "请先点「重新采集」")
            r.all_done = True
            self._refresh_progress(r)
            return self._merge(r)

        if self._pose_counts.get(pose, 0) >= int(POSE_QUOTA.get(pose, 0)):
            r.code = "POSE_FULL"
            r.message = f"✅ {POSE_LABEL[pose]} 已采满"
            r.action = f"请换个姿态 · 还缺：{self.missing_text()}"
            self._refresh_progress(r)
            return self._merge(r)

        # ── 5. 提特征（对齐 + SFace + L2）────────────────────────
        try:
            feat = self.recognizer.feature(frame_bgr, lm)
        except Exception as exc:
            r.code = "ERR"
            r.message = f"❌ 特征提取失败: {exc}"
            return self._merge(r)

        # ── 6. 去重（A3-7 硬门槛）关键在「和谁比」───────────────
        # 比对本人的**全部已有样本**，因为去重的目标是「不要重复的人脸数据」。
        existing = feature_repo.list_features(self._conn, self.person_id)
        if existing:
            sims = np.stack(existing) @ feat
            if float(sims.max()) >= C.Recognize.DEDUP_THRESHOLD:
                r.duplicated = True
                r.code = "DUP"
                r.message = f"❌ 与已有样本重复（{float(sims.max()):.2f}）"
                # ★ 2026-10-16：提示改得可执行 —— 用户"定住不动"时正脸会被反复去重，
                #   只说"重复"会让人以为是 bug。
                r.action = "请微微调整表情或位置（同姿势太像会被去重）"
                self._refresh_progress(r)
                return self._merge(r)

        # ── 7. 入库（采集即入库，T3-7；v2.4 起带 pose）───────────
        try:
            with rdb.transaction(self._conn):
                fid = feature_repo.insert_feature(
                    self._conn, self.person_id, feat,
                    quality=float(gr.metrics.get("sharpness", 0.0)) if gr.metrics else None,
                    pose=pose,
                    commit=False,
                )
                self._new_feature_ids.append(int(fid))
                if self.save_photos:
                    raw_rel, aligned_rel = self._save_photos(frame_bgr, lm)
                    pht = photo_repo.insert_photo(
                        self._conn, self.person_id, raw_rel, aligned_rel,
                        commit=False,
                    )
                    self._new_photo_ids.append(int(pht))
                    self._new_photo_paths.extend(
                        [p for p in (raw_rel, aligned_rel) if p])
        except Exception as exc:
            r.code = "ERR"
            r.message = f"❌ 入库失败: {exc}"
            return self._merge(r)

        self._pose_counts[pose] = self._pose_counts.get(pose, 0) + 1

        r.accepted = True
        r.code = "OK"
        r.message = f"✅ 已保存 {self.total_saved}/{TOTAL_QUOTA}"
        self._refresh_progress(r)

        if self.pose_complete:
            r.all_done = True
            r.message = ("✅ 采集完成！已采满 5 张"
                         f"（正脸{POSE_QUOTA['front']} + 左{POSE_QUOTA['left']}"
                         f" + 右{POSE_QUOTA['right']}）")

        return self._merge(r)

    # ------------------------------------------------------------ 状态重置

    def fresh_result(self, code: str = "", message: str = "") -> SubmitResult:
        """构造一个「只反映当前进度与姿态引导、无本帧事件」的结果。

        界面在「刚开始」这类时刻应该用它来刷新，
        而不是回放上一帧的结果 —— 否则会显示过期的门控提示。
        """
        r = SubmitResult(code=code, message=message)
        return self._merge(r)

    # ------------------------------------------------------------ 内部

    def _refresh_progress(self, r: SubmitResult) -> None:
        """把进度与姿态软引导灌进结果对象。"""
        r.total_done = self.total_saved
        r.total_quota = TOTAL_QUOTA
        # ★ v2.6：提示按"还缺几张"给（不再是笼统的"转一下头"）
        r.pose_hint = self.next_pose_hint()
        r.pose_counts = dict(self._pose_counts)
        r.pose_covered = self.pose_covered
        r.pose_missing = self.pose_missing          # ★ v2.4 配额还缺多少

    # 姿态桶常量
    POSE_FRONT = "front"
    POSE_LEFT = "left"
    POSE_RIGHT = "right"
    POSE_TRANSITION = "transition"      # 过渡带：不入库

    @staticmethod
    def signed_yaw(landmarks, face_w: float) -> float:
        """带符号的鼻偏 =（鼻尖x − 双眼中点x）/ 脸宽。非法输入返回 0.0。

        `face_metrics.nose_offset_ratio` 取的是**绝对值**（门控只看幅度），
        这里要方向，所以自己算一遍。
        """
        if landmarks is None or len(landmarks) < 3 or face_w <= 1e-6:
            return 0.0
        eye_mid_x = (float(landmarks[0][0]) + float(landmarks[1][0])) / 2.0
        nose_x = float(landmarks[2][0])
        return (nose_x - eye_mid_x) / float(face_w)

    @classmethod
    def classify_pose(cls, landmarks, face_w: float) -> str:
        """本帧姿态桶：front / left / right / **transition**（过渡带）。

        ★ 方向语义（v2.4 修正为「以用户视角为准」）：
          镜像预览（默认开）下，**用户向左转头 → 鼻子落在画面左侧 → yaw 为负**。
          所以 `yaw ≤ −SIDE_RATIO → left`（用户左转）、`yaw ≥ +SIDE_RATIO → right`。
          （旧 `_pose_of` 的左右是反的 —— 它自己的注释就写着"命名反了不影响覆盖判定"，
           因为那时只服务于软引导文案；现在提示语要说"请向左转头 ←"，方向必须对。）
        """
        if landmarks is None or len(landmarks) < 3 or face_w <= 1e-6:
            return cls.POSE_FRONT              # 数据非法 → 当正脸，不阻塞
        y = cls.signed_yaw(landmarks, face_w)
        if y <= -SIDE_RATIO:
            return cls.POSE_LEFT
        if y >= SIDE_RATIO:
            return cls.POSE_RIGHT
        if abs(y) <= FRONT_RATIO:
            return cls.POSE_FRONT
        return cls.POSE_TRANSITION

    @classmethod
    def _pose_of(cls, landmarks, face_w: float) -> str:
        """[兼容保留] 只返回 front/left/right（过渡带并入 front）。

        旧自检脚本仍在使用；**新代码请用 `classify_pose()`**。
        """
        p = cls.classify_pose(landmarks, face_w)
        return cls.POSE_FRONT if p == cls.POSE_TRANSITION else p

    def _merge(self, r: SubmitResult) -> SubmitResult:
        """把「本帧特有信息」之外的基础进度补齐，落为 last_result。

        注意：被去重丢弃 / 门控失败的帧，也要带上正确进度，
        否则界面会显示上一次的旧数字（幽灵数据的老毛病）。
        """
        self._refresh_progress(r)
        # ★ 累计拦截统计（诊断用）。只统计真实提交的帧，
        #   不统计 begin/fresh_result 造出来的「无事件」结果（code 为空）。
        if r.code:
            self._code_counts[r.code] = self._code_counts.get(r.code, 0) + 1
        self._last_result = r
        return r

    def _save_photos(self, frame_bgr, lm) -> tuple[str | None, str | None]:
        """存原图 + 112 对齐图，返回**相对**路径（相对 photos 根）。

        A3-17：两个文件都要落到 face_data/photos/{student_no}/ 下。
        文件名带时间戳 + 序号，永不覆盖。
        """
        self._photo_seq += 1
        sub = Path(self.student_no) / f"{self._today()}_{self._photo_seq:02d}"
        rel_raw = sub.with_name(sub.name + "_raw.jpg")
        rel_align = sub.with_name(sub.name + "_aligned.jpg")

        abs_raw = Path(C.PHOTOS_DIR) / rel_raw
        abs_align = Path(C.PHOTOS_DIR) / rel_align
        abs_raw.parent.mkdir(parents=True, exist_ok=True)

        raw_ok = write_image_safe(abs_raw, frame_bgr)

        align_ok = False
        try:
            aligned = self.recognizer.align(frame_bgr, lm)
            align_ok = write_image_safe(abs_align, aligned)
        except Exception as exc:
            if C.DEBUG:
                print(f"[enroll] 对齐图保存失败: {exc}")

        return (rel_raw.as_posix() if raw_ok else None,
                rel_align.as_posix() if align_ok else None)

    @staticmethod
    def _today() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")


# ================================================================
# 中文路径安全的图片读写（★ 不要换成 cv2.imread / cv2.imwrite）
# ================================================================
def load_image_safe(path):
    """读图，支持中文路径。失败返回 None。

    原理：`np.fromfile` 走 Python 的文件 IO（认识中文路径），
    `cv2.imdecode` 从内存解码 —— 不经过 OpenCV 那套不认中文的路径处理。
    """
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img if img is not None and img.size > 0 else None
    except Exception:
        return None


def write_image_safe(path, img_bgr) -> bool:
    """写图，支持中文路径。返回是否成功。

    与读图同理：先 `cv2.imencode` 编到内存，再 `tofile` 落盘。
    """
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(p.suffix or ".jpg", img_bgr)
        if not ok:
            return False
        buf.tofile(str(p))
        return True
    except Exception:
        return False


# ================================================================
# 便捷入口（给界面/测试用）
# ================================================================
def make_gallery(features) -> np.ndarray:
    """特征列表 → (M,128) float32 矩阵。空返回 (0,128)。"""
    if not features:
        return np.zeros((0, C.Recognize.FEATURE_DIM), dtype=np.float32)
    return np.stack([np.asarray(f, dtype=np.float32).reshape(-1) for f in features])


def is_duplicate(new_feat, existing_feats,
                 threshold: float | None = None) -> tuple[bool, float]:
    """去重判定。返回 (是否重复, 最高相似度)。

    与设计方案 5.4 的参考实现一致，额外返回相似度便于界面展示。
    """
    thr = C.Recognize.DEDUP_THRESHOLD if threshold is None else threshold
    if existing_feats is None or len(existing_feats) == 0:
        return False, 0.0
    g = make_gallery(existing_feats)
    q = l2_normalize(new_feat)
    sim = float((g @ q).max())
    return sim >= thr, sim
