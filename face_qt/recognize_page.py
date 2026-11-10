"""识别页（M4-9）。

设计依据：实施方案 T4-9、设计方案 6.2。

布局：
    ┌───────────────┬──────────────────────┐
    │               │ 识别结果（姓名/相似度）│
    │   实时预览     │ 打卡状态（已记录/新记）│
    │  (人脸框)      │ 本时段已到名单        │
    │               │ 相似脸 → 人工确认按钮  │
    ├───────────────┴──────────────────────┤
    │ 开始识别 · 停止 · 刷新名单            │
    └──────────────────────────────────────┘

★ 关键设计：**识别与界面解耦**（沿用录入页的成熟结构）
   所有识别逻辑在 `service.AttendService` 里；本页只做三件事：
     1. 把帧喂给 service（`_on_frame` → `svc.submit_frame`）
     2. 把 `AttendResult` 渲染出来（`apply_result`）
     3. 处理按钮点击（含"人工确认为本人并补记"）
   于是 `AttendResult → 界面文字` 这一段是**纯函数式的**（`describe_result`），
   不开摄像头、不启动 Qt 事件循环也能测（A3-19 的教训：只在开摄像头时
   才执行的代码行，py_compile 测不到）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from capture import CaptureThread, OpenDeviceThread
from core import config as C
from core.detector import FaceDetector, draw_hud
from core.recognizer import FaceRecognizer
from image_utils import bgr_to_qpixmap
from repository import attendance_repo as att_repo
from service import attend_service as AS


# ================================================================
# 小工具：样式只在变化时才设置
# ================================================================
def _set_css(widget, css: str) -> None:
    """只在样式真的变化时才调 setStyleSheet。

    ★ 为什么（2026-10-15 卡顿优化）：识别/录入是**每帧**刷新界面，
    而无脑 setStyleSheet 会触发 Qt 重新解析样式表 + 重算控件，
    单次可能几毫秒 —— 每帧几次就足以把 30 FPS 拉到 10 几帧。
    """
    if getattr(widget, "_last_css", None) != css:
        widget.setStyleSheet(css)
        widget._last_css = css


def _set_text(widget, text: str) -> None:
    """只在文本真的变化时才 setText。

    ★ 为什么（2026-10-16 预览区「闪黑」排查）：
      每帧无脑 setText 会触发 QLabel 的 updateGeometry → LayoutRequest；
      右侧面板的标签都带 wordWrap，改字会重算换行、改变 sizeHint，
      QSplitter 随之微调两侧宽度 → **左侧预览 QLabel 被 resize** →
      Qt 先把它的背景（深色 #111）刷出来，下一帧才贴回画面 ——
      表现就是「预览区闪黑」。识别页的明细行每帧都在变（相似度数字），
      所以这条尤其明显。只在变化时更新即可根治。
    """
    if getattr(widget, "_last_text", None) != text:
        widget.setText(text)
        widget._last_text = text


def face_labels(n_faces: int, primary_index: int):
    """给画面里每张脸定「标签 + 颜色」——纯函数，可脱离 Qt / 摄像头测。

    多脸时的语义（**2026-10-16 修订**）：
        · 主脸（离镜头最近，框最大）→ 绿框「识别对象」
        · 其余脸                     → **灰框「非识别对象」**

    为什么把「背景」改掉：
        ① 「背景」这个词有歧义 —— 用户实测中把它理解成"画面背景"，而它
           实际指的是"画面里的另一个人"（真用户都读错了，说明词不对）。
        ② 原本其余脸用**橙框**（`COLOR_BOX_LOW`），而橙色在本页 / 检测页的
           含义是「质量不达标」—— 但"没被采用的那张脸"可能质量很好，
           只是没轮到他。同一个颜色两种意思会误导用户。

    Returns:
        (good_flags, labels, colors) 三个等长列表，直接喂给 `detector.draw`。
    """
    good_flags: list[bool] = []
    labels: list[str] = []
    colors: list = []
    for i in range(n_faces):
        if n_faces <= 1 or primary_index < 0:
            good_flags.append(True)
            labels.append("")
            colors.append(C.Detect.COLOR_BOX)
        elif i == primary_index:
            good_flags.append(True)
            labels.append("识别对象")
            colors.append(C.Detect.COLOR_BOX)
        else:
            good_flags.append(True)
            labels.append("非识别对象")
            colors.append(C.Detect.COLOR_BOX_SKIP)
    return good_flags, labels, colors


# ================================================================
# ★ 纯函数：AttendResult → 界面文字（可脱离 Qt 测试）
# ================================================================
def describe_result(r: AS.AttendResult) -> dict:
    """把 AttendResult 翻译成界面要显示的文本与颜色。

    返回:
        {
          "title": str,          # 结果区大字（姓名 / 未识别 / ...）
          "title_color": str,
          "detail": str,         # 明细行（相似度、gap、置信度）
          "status": str,         # 打卡状态行
          "status_color": str,
          "can_confirm": bool,   # 是否亮出「人工确认补记」按钮
          "identified": bool,
          "marked": bool,
        }
    这是本页唯一需要单独测的逻辑，纯函数、无副作用。
    """
    code = r.code or ""

    # ── 结果区（大字）─────────────────────────────────────────
    if code in ("OK", "ALREADY") and r.name:
        title = r.name
        title_color = "#0a0"
        if r.student_no:
            title += f"  ({r.student_no})"
    elif code == "CONFIRM" and r.name:
        # 多帧确认（v2.9）：只是多等一帧，**不是错误**，所以用蓝色不用红/橙
        title = f"{r.name}  ·  确认中"
        title_color = "#06c"
    elif code == "UNCERTAIN" and r.name:
        title = f"？ {r.name}"
        title_color = "#c60"
    elif code == "UNKNOWN":
        title = "未识别"
        title_color = "#c00"
    elif code in ("G0", "G1", "G2", "G3", "G4", "G5"):
        title = "画面质量不合格"
        title_color = "#c00"
    elif code == "MULTI_FACE":
        title = "画面中不止一个人"
        title_color = "#c60"
    elif code == "LIVENESS":
        # 大字直接显示动作指令，用户一眼就知道该干嘛
        liv = getattr(r, "liveness", None)
        title = (liv.challenge_cn if liv is not None and liv.challenge_cn
                 else "请完成活体动作")
        title_color = "#06c"
    elif code == "NO_FACE":
        title = "请进入画面"
        title_color = "#888"
    elif code == "EMPTY":
        title = "库里还没有人"
        title_color = "#c60"
    elif code == "ERR":
        title = "出错了"
        title_color = "#c00"
    else:
        title = "—"
        title_color = "#888"

    # ── 明细行（相似度 / gap / 置信度）────────────────────────
    parts = []
    if code == "LIVENESS":
        liv = getattr(r, "liveness", None)
        if liv is not None:
            # ★ 台阶化显示（2026-10-16）：progress 每帧都在变，若逐 1% 显示
            #   就会**每帧** setText → QLabel 重算尺寸 → 布局抖动 → 预览区
            #   跟着 resize（表现为"闪 / 卡"）。按 20% 台阶显示，画面上足够
            #   看出"到位了没有"，但绝大多数帧文本不变。
            parts.append(f"动作进度 {int(liv.progress * 5 + 1e-6) * 20}%")
    if r.confidence:
        conf_cn = {"sure": "确定", "likely": "大概率",
                   "borderline": "边界", "none": "—"}.get(r.confidence, r.confidence)
        parts.append(f"置信度 {conf_cn}")
    if r.similarity > 0:
        parts.append(f"相似度 {r.similarity:.3f}")
    if r.runner_up_sim > 0:
        parts.append(f"次高 {r.runner_up_sim:.3f}")
    if r.gap > 0 and r.person_id is not None:
        mark = "⚠️ " if r.gap < C.Recognize.GAP_MIN else ""
        parts.append(f"{mark}差距 {r.gap:.3f}")
    if r.n_faces >= 2:
        parts.append(f"画面 {r.n_faces} 张脸")
    if r.n_persons:
        parts.append(f"库内 {r.n_persons} 人")
    detail = " · ".join(parts) if parts else "—"

    # ── 多脸提示（★ 2026-10-15：多脸不再整帧放弃，改为按主脸识别）──
    #   校门口排队时后面的人露脸不该让前面的人打不了卡，
    #   所以这里只**告知**用户「是按哪张脸认的」，不作为错误。
    multi_note = ""
    if r.n_faces >= 2:
        if r.person_id is not None:
            multi_note = (f"ℹ️ 画面里还有 {r.n_faces - 1} 张脸，"
                          "已按离镜头最近的（框最大的）那张识别")
        else:
            multi_note = (f"ℹ️ 画面里有 {r.n_faces} 张脸，"
                          "已按框最大的那张识别，但没认出来")

    # ── 打卡状态行 ──────────────────────────────────────────
    if r.marked:
        status = f"✅ 新记一次打卡（{r.marked_at}）"
        status_color = "#0a0"
    elif code == "ALREADY":
        # r.message 自带 "ℹ️ xxx"，别再叠一个前缀
        msg = (r.message or "本时段已记录").replace("ℹ️", "").strip()
        status = f"ℹ️ {msg}"
        if getattr(r, "liveness_skipped", False):
            # ★ 关键：说明"为什么这次没让我做动作"，否则用户以为活体没工作
            status += " · 已打卡，本次不再要求活体动作"
        status_color = "#068"
    elif code == "UNCERTAIN":
        status = "⚠️ 疑似张冠李戴，未自动打卡 —— 确认为本人后可补记"
        status_color = "#c60"
    elif code == "CONFIRM":
        # 多帧确认：防"某一帧恰好超阈值"的偶发误判；只是多等一帧，不算错误
        status = "多帧确认中 —— 保持正对镜头即可，不用动（马上就记）"
        status_color = "#068"
    elif code in ("OK",):
        status = r.message or "✅ 成功"
        status_color = "#0a0"
    elif code == "LIVENESS":
        status = "🧬 活体校验中 —— 防照片/翻拍，完成动作后自动打卡"
        status_color = "#06c"
    elif code in ("UNKNOWN", "EMPTY"):
        status = "未写入考勤"
        status_color = "#888"
    else:
        status = r.message or "—"
        status_color = "#888"

    # 只有「识别出一个人但没写库（相似脸）」时才允许人工补记
    can_confirm = bool(r.person_id is not None and not r.marked
                       and code == "UNCERTAIN")

    return {
        "title": title,
        "title_color": title_color,
        "detail": detail,
        "status": status,
        "status_color": status_color,
        "can_confirm": can_confirm,
        "identified": bool(r.identified),
        "marked": bool(r.marked),
        "multi_note": multi_note,
    }


# ================================================================
# 识别页
# ================================================================
class RecognizePage(QWidget):
    """人脸识别（1:N）+ 考勤打卡页。"""

    def __init__(self, detector: FaceDetector, recognizer: FaceRecognizer,
                 overlay, log_fn):
        super().__init__()
        self.detector = detector
        self.recognizer = recognizer
        self.overlay = overlay
        self.log = log_fn

        self.svc: AS.AttendService | None = None
        self.cap = None
        self.thread: CaptureThread | None = None
        self.open_thread: OpenDeviceThread | None = None
        self._last_info: dict = {}
        # ★ 自动刷新计数：service 发现库变了会自动 reload gallery，
        #   这里只负责"变了就写一行日志"，让用户知道不用再手点。
        self._seen_reloads = 0
        self._build()

    # ------------------------------------------------------------ UI
    def _build(self) -> None:
        outer = QVBoxLayout(self)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("摄像头:"))
        self.cam_combo = QComboBox()
        for i in range(4):
            self.cam_combo.addItem(f"设备 {i}", i)
        self.cam_combo.setFixedWidth(100)
        bar.addWidget(self.cam_combo)

        self.btn_start = QPushButton("▶ 开始识别")
        self.btn_start.clicked.connect(self.start_capture)
        bar.addWidget(self.btn_start)

        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.btn_stop)

        self.btn_reload = QPushButton("🔄 刷新名单")
        self.btn_reload.setToolTip("刚录入完新人后点一下，立刻就能识别到")
        self.btn_reload.clicked.connect(self.reload_gallery)
        bar.addWidget(self.btn_reload)

        self.chk_mirror = QPushButton("镜像: 开")
        self.chk_mirror.setCheckable(True)
        self.chk_mirror.setChecked(C.UI.MIRROR_PREVIEW)
        self.chk_mirror.clicked.connect(self._toggle_mirror)
        bar.addWidget(self.chk_mirror)

        self.btn_liveness = QPushButton(
            "活体: " + ("开" if C.Liveness.ENABLED else "关"))
        self.btn_liveness.setCheckable(True)
        self.btn_liveness.setChecked(C.Liveness.ENABLED)
        self.btn_liveness.setToolTip(
            "开启后，识别打卡前需完成一个随机动作（转头/张嘴）—— 防照片、防翻拍。\n"
            "改动在下次「开始识别」生效。")
        self.btn_liveness.clicked.connect(self._toggle_liveness)
        bar.addWidget(self.btn_liveness)

        # ★ 2026-10-19：打卡成功后同一个人不再被要求做动作（冷却），
        #   演示/验收时想再看一次活体，就需要这个入口 ——
        #   否则会被误认为"活体没生效"（问题 16）。
        self.btn_relive = QPushButton("🔄 重新校验活体")
        self.btn_relive.setToolTip(
            "让镜头前这位重新做一次活体动作。\n"
            "默认情况下「本时段已打卡」的人不再被要求动作（他不会产生新记录）。")
        self.btn_relive.clicked.connect(self.relive)
        bar.addWidget(self.btn_relive)

        bar.addStretch()
        self.fps_label = QLabel("FPS --")
        f = QFont(); f.setBold(True); self.fps_label.setFont(f)
        bar.addWidget(self.fps_label)
        outer.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)

        # ── 左：预览 ─────────────────────────────────────────
        self.video = QLabel("点「开始识别」打开摄像头\n\n"
                            "已录入的人正对镜头即可自动打卡")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(560, 400)
        self.video.setStyleSheet(
            "background:#111;color:#888;border:1px solid #333;font-size:13px;")
        split.addWidget(self.video)

        # ── 右：结果面板 ─────────────────────────────────────
        right = QWidget()
        rl = QVBoxLayout(right)

        gb_res = QGroupBox("识别结果")
        gl = QVBoxLayout(gb_res)
        self.lb_title = QLabel("—")
        self.lb_title.setFont(QFont("Microsoft YaHei", 18, QFont.Weight.Bold))
        self.lb_title.setWordWrap(True)
        gl.addWidget(self.lb_title)
        self.lb_detail = QLabel("—")
        self.lb_detail.setFont(QFont("Consolas", 10))
        self.lb_detail.setWordWrap(True)
        gl.addWidget(self.lb_detail)
        # ★ 多脸提示行（2026-10-15）：画面有 ≥2 张脸时告知「按哪张认的」，
        #   不作错误处理 —— 校门口后面有人露脸不该挡前面的人打卡。
        self.lb_multi = QLabel("")
        self.lb_multi.setWordWrap(True)
        self.lb_multi.setStyleSheet("color:#068;font-size:12px;")
        gl.addWidget(self.lb_multi)
        rl.addWidget(gb_res)

        gb_st = QGroupBox("打卡状态")
        sl = QVBoxLayout(gb_st)
        self.lb_status = QLabel("—")
        self.lb_status.setWordWrap(True)
        sl.addWidget(self.lb_status)
        self.btn_confirm = QPushButton("✅ 确认为本人并补记")
        self.btn_confirm.setEnabled(False)
        self.btn_confirm.setToolTip("相似脸（差距过小）时，人工确认后补记一次")
        self.btn_confirm.clicked.connect(self.confirm_manual)
        sl.addWidget(self.btn_confirm)
        rl.addWidget(gb_st)

        gb_list = QGroupBox("本时段已到名单")
        ll = QVBoxLayout(gb_list)
        self.name_list = QListWidget()
        self.name_list.setMinimumHeight(150)
        ll.addWidget(self.name_list)
        self.lb_count = QLabel("0 人")
        self.lb_count.setFont(QFont("Consolas", 10))
        ll.addWidget(self.lb_count)
        rl.addWidget(gb_list)

        rl.addStretch()
        right.setMinimumWidth(380)      # ★ 锁住右侧最小宽度，别被文字挤动
        split.addWidget(right)
        split.setSizes([700, 460])
        # ★ 额外空间只给左侧预览，右侧保持宽度不随文字变化而伸缩
        #   （否则每帧改字 → 布局抖动 → 左侧预览控件 resize → 闪黑）
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)

        self.fps_timer = QTimer(self)
        self.fps_timer.setInterval(C.UI.FPS_INTERVAL_MS)
        self.fps_timer.timeout.connect(self._refresh)

    # ------------------------------------------------------------ 启动
    def start_capture(self) -> None:
        if self.thread is not None or self.open_thread is not None:
            return
        # 采集服务（不开摄像头也要先建，之后本地帧也能识别）
        if self.svc is None or not self.svc.active:
            self.svc = AS.AttendService(detector=self.detector,
                                        recognizer=self.recognizer)
            n = self.svc.begin()
            self._seen_reloads = 0
            self.log(f"识别服务就绪，库内 {n} 条特征 / {self.svc.matcher.n_persons} 人"
                     f"（时段 {self.svc.session_key}）")
            if n == 0:
                self._warn_once_empty()

        index = self.cam_combo.currentData()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.overlay.show_message("正在打开摄像头")
        self.log(f"打开设备 {index} …")
        self.open_thread = OpenDeviceThread(index, fast=True)
        self.open_thread.done.connect(self._on_opened)
        self.open_thread.start()

    def _warn_once_empty(self) -> None:
        _set_text(self.lb_status, "⚠️ 库里还没有样本 —— 请先到「② 录入」录一个人")
        _set_css(self.lb_status, "color:#c60;font-weight:bold;")

    def _on_opened(self, cap, profile) -> None:
        self.open_thread = None
        if cap is None:
            self.overlay.stop()
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.log("❌ 打开摄像头失败")
            self.lb_status.setText("❌ 摄像头打不开 —— 检查是否被其它程序占用")
            self.lb_status.setStyleSheet("color:#c00;font-weight:bold;")
            return
        self.cap = cap
        self.log(f"✅ {profile.resolution}  {profile.backend}")
        self.thread = CaptureThread(cap, self._process, target_fps=30,
                                    mirror=self.chk_mirror.isChecked())
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.failed.connect(self._on_failed)
        self.thread.start()
        self.fps_timer.start()

    def _toggle_mirror(self) -> None:
        on = self.chk_mirror.isChecked()
        self.chk_mirror.setText("镜像: " + ("开" if on else "关"))
        if self.thread is not None:
            self.thread.set_mirror(on)

    def _toggle_liveness(self) -> None:
        """开关活体检测（改动在下次「开始识别」重建服务时生效）。"""
        on = self.btn_liveness.isChecked()
        C.Liveness.ENABLED = bool(on)
        self.btn_liveness.setText("活体: " + ("开" if on else "关"))
        self.log(f"活体检测：{'开' if on else '关'}（下次「开始识别」生效）")

    def relive(self) -> None:
        """让镜头前这位重新做一次活体动作（已打卡的人默认会被免掉）。"""
        if self.svc is None or not self.svc.active:
            self.log("请先点「▶ 开始识别」")
            return
        if self.svc.liveness is None:
            self.log("活体检测当前是关闭的 —— 先点「活体: 开」，再「开始识别」")
            return
        self.svc.reset_liveness()
        self.log("🔄 已重新要求活体动作，请按屏幕提示做")

    # ------------------------------------------------------------ 帧处理
    def _process(self, frame):
        """工作线程：检测 + 识别 + 打卡（识别是热路径，>200ms 的活不能放 UI 线程）。"""
        H, W = frame.shape[:2]
        pw = C.UI.PREVIEW_WIDTH
        if W > pw:
            s = pw / W
            work = cv2.resize(frame, (pw, int(H * s)), interpolation=cv2.INTER_AREA)
        else:
            work = frame

        faces = self.detector.detect(work)
        n = 0 if faces is None else len(faces)

        r = None
        if self.svc is not None and self.svc.active:
            # ★ 复用上面已检测的结果，避免 service 内部再检测一次
            #   （YuNet 在 960×540 上约 21 ms，白做一次就是 21 ms/帧）
            r = self.svc.submit_frame(work, faces)

        # ★ 多脸时标出「系统认的是哪张脸」（主脸），其余脸只标注、不报警 ——
        #   多脸已不是错误（2026-10-15 修改），不该整片变红吓人。
        #   ★ 2026-10-16：其余脸由「背景」(橙框) 改为「非识别对象」(灰框)，
        #     见 face_labels() 的 docstring。
        primary_i = r.primary_index if r is not None else -1
        good_flags, labels, colors = face_labels(n, primary_i)
        canvas = self.detector.draw(work, faces, good_flags=good_flags,
                                    labels=labels, colors=colors)
        draw_hud(canvas, 0.0, n, self._hud_text(r))
        return canvas, {"faces": n, "_result": r}

    def _hud_text(self, r) -> str:
        if self.svc is None or not self.svc.active:
            return "未开始"
        if r is not None and r.code == "LIVENESS":
            liv = getattr(r, "liveness", None)
            return f"活体 {liv.hint}" if liv is not None else "活体校验中"
        if r is not None and r.name:
            return f"识别：{r.name}"
        return "识别中…"

    def _on_frame(self, frame, info) -> None:
        if self.overlay.isVisible():
            self.overlay.stop()
        # ★ 防御：只在控件有有效尺寸、且缩放结果非空时才贴图。
        #   否则 setPixmap 一个空 pixmap 会把标签清成深色背景 → 闪黑。
        size = self.video.size()
        pm = bgr_to_qpixmap(frame, 0)
        if (pm is not None and not pm.isNull()
                and size.width() > 1 and size.height() > 1):
            scaled = pm.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
            if not scaled.isNull():
                self.video.setPixmap(scaled)
        self._last_info = info
        # ★ 名单自动更新提示（录完/删完不用再手点「刷新名单」）
        svc = self.svc
        if svc is not None and svc.gallery_reloads != self._seen_reloads:
            self._seen_reloads = svc.gallery_reloads
            m = svc.matcher
            if m is not None:
                self.log(f"🔄 名单已自动更新：{m.n_features} 条特征 / {m.n_persons} 人")
        r = info.get("_result")
        if r is not None:
            self.apply_result(r)

    def _on_failed(self, msg: str) -> None:
        self.log("❌ " + msg)
        self.stop_capture()

    # ------------------------------------------------------------ 渲染
    def apply_result(self, r: AS.AttendResult) -> None:
        """把 AttendResult 渲染到界面。可脱离摄像头单独调用（便于测试）。"""
        d = describe_result(r)

        _set_text(self.lb_title, d["title"])
        _set_css(self.lb_title, f"color:{d['title_color']};")
        _set_text(self.lb_detail, d["detail"])
        _set_text(self.lb_multi, d.get("multi_note", ""))
        _set_text(self.lb_status, d["status"])
        _set_css(self.lb_status, f"color:{d['status_color']};")
        if self.btn_confirm.isEnabled() != bool(d["can_confirm"]):
            self.btn_confirm.setEnabled(d["can_confirm"])
        self._last_result = r

        if d["marked"]:
            self._refresh_name_list()

    def _refresh_name_list(self) -> None:
        """刷新「本时段已到名单」（只在有新打卡时调用，省开销）。"""
        self.name_list.clear()
        if self.svc is None or self.svc.conn is None:
            self.lb_count.setText("0 人")
            return
        try:
            rows = att_repo.list_session(self.svc.conn, self.svc.session_key)
        except Exception:
            rows = []
        for row in rows:
            ts = str(row["ts"])
            hhmm = ts[11:19] if len(ts) >= 19 else ts
            it = QListWidgetItem(f"{row['name']}  ({row['student_no']})  {hhmm}")
            self.name_list.addItem(it)
        self.lb_count.setText(f"{len(rows)} 人")

    def _refresh(self) -> None:
        info = self._last_info or {}
        self.fps_label.setText(f"FPS {info.get('fps', 0.0):5.1f}")

    # ------------------------------------------------------------ 按钮
    def reload_gallery(self) -> None:
        """手动刷新 gallery（T4-8 的界面出口，A4-12）。"""
        if self.svc is None or not self.svc.active:
            self.log("请先点「开始识别」")
            return
        n = self.svc.reload_gallery()
        self.log(f"🔄 gallery 已刷新：{n} 条特征 / {self.svc.matcher.n_persons} 人")

    def confirm_manual(self) -> None:
        """人工确认为本人后补记（A4-11 的兜底出口）。"""
        if self.svc is None or not self.svc.active:
            return
        r = getattr(self, "_last_result", None)
        if r is None or r.person_id is None:
            self.log("当前没有可确认的识别结果")
            return
        res = self.svc.mark_manual(r.person_id)
        self.apply_result(res)
        self.log(res.message)

    def stop_capture(self) -> None:
        if self.thread is not None:
            self.thread.stop()
            self.thread = None
        elif self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.fps_timer.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.fps_label.setText("FPS --")
        self._last_info = {}

    def close_service(self) -> None:
        """窗口关闭时调用：结束识别会话。"""
        if self.svc is not None and self.svc.active:
            summary = self.svc.summarize()
            if summary:
                self.log(f"　帧统计：{summary}")
            self.svc.finish()
        self.svc = None
        self.stop_capture()

    # ------------------------------------------------------------ 辅助
    def _warn(self, title: str, text: str) -> None:
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(self, title, text)
