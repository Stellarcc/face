"""录入页（M3-4）· v2.6 主从布局重写。

设计依据：`D:\face\录入页改版_设计方案.md`（第四节规则 / 第六节布局 / 第七节视觉）。

布局（对齐用户提供的浅色卡片参考稿）：
    ┌──────────────────────────────────────────────────────────────┐
    │ 学生名单                              [＋ 添加学生] [🔄 刷新] │
    │ ┌──────┬──────┬────────┬──────────────┬──────────┬────────┐  │
    │ │ 学号 │ 姓名 │  院系  │     样本     │   状态   │  操作  │  │
    │ └──────┴──────┴────────┴──────────────┴──────────┴────────┘  │
    ├──────────┬──────────────┬────────────────┬──────────────────┤
    │①学生信息 │  ②摄像头     │  ③采集进度     │  ④实时检测       │
    │ 学号 ___ │  [预览画面]  │ 已采 3/5       │ 门控 / 本帧状态  │
    │ 姓名 ___ │  设备▾ 开始  │ 正1 正2 正3    │ 姿态计数         │
    │ 院系 ___ │  停止 本地照 │ 左  右         │ FPS              │
    │ 保存/取消│  镜像        │ 完成 / 放弃    │                  │
    └──────────┴──────────────┴────────────────┴──────────────────┘

★ 三条设计约束（都是踩过坑换来的）
  1. **采集与界面解耦**：所有采集逻辑在 `service.EnrollService`；
     本页只做"喂帧 / 渲染 / 按钮"，于是 `SubmitResult → 界面文字`
     这一段是**纯函数**（`describe_result`），不开摄像头也能测（A3-19）。
  2. **名单是"读模型"**：`service.roster_service` 负责样本完成度与状态文案，
     界面不写 SQL、不拼文件路径。
  3. **每帧只写有变化的控件**（`_set_text` / `_set_css`）：录入是每帧刷新，
     无脑 setText 会触发 QLabel 重排 → 布局抖动 → 预览区闪黑（问题 07）。
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGraphicsDropShadowEffect,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QStyledItemDelegate, QStyleOptionViewItem, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from capture import CaptureThread, OpenDeviceThread
from core import config as C
from core.detector import FaceDetector, draw_hud
from core.recognizer import FaceRecognizer
from image_utils import bgr_to_qpixmap
from repository import db as rdb
from repository import feature_repo
from service import enroll_service as ES
from service import person_admin_service as PA
from service import roster_service as RS


# ================================================================
# 浅色卡片主题（设计方案第七节）
# ================================================================
C_OK = RS.C_OK        # 已满 / 成功
C_INFO = RS.C_INFO    # 进行中 / 主色
C_MUTED = RS.C_MUTED  # 未采集 / 次文字（弱）
C_WARN = RS.C_WARN    # 需注意（去重 / 旧版 / 姿态已满）
C_ERR = "#DC2626"     # 错误
C_TEXT = "#1F2937"    # 正文（**不用纯黑**）
C_SUB = "#6B7280"     # 次要文字

_THEME = f"""
QWidget#enrollPage {{ background:#F4F6FA; }}
QFrame#card {{ background:#FFFFFF; border:1px solid #E3E8F0; border-radius:10px; }}
QFrame#hr {{ background:#EEF1F6; border:none; }}
QLabel {{ color:{C_TEXT}; background:transparent; }}
QLabel#cardTitle {{ color:{C_TEXT}; font-size:13px; font-weight:bold; }}
QLabel#muted {{ color:{C_SUB}; font-size:12px; }}
QLabel#who {{ color:{C_INFO}; font-size:14px; font-weight:bold; }}
QLineEdit {{
    background:#FFFFFF; border:1px solid #D7DEEA; border-radius:6px;
    padding:5px 8px; color:{C_TEXT};
}}
QLineEdit:read-only {{ background:#F5F7FA; color:{C_SUB}; }}
QLineEdit:focus {{ border-color:#1F6FEB; }}
QPushButton {{
    background:#FFFFFF; border:1px solid #D7DEEA; border-radius:6px;
    padding:5px 10px; color:{C_TEXT}; font-size:12px;
}}
QPushButton:hover {{ border-color:#1F6FEB; color:#1F6FEB; }}
QPushButton:pressed {{ background:#E8F1FE; }}
QPushButton:disabled {{ color:#9CA3AF; border-color:#E3E8F0; background:#F9FAFB; }}
QPushButton#primary {{
    background:#1F6FEB; border:1px solid #1F6FEB; color:#FFFFFF; font-weight:bold;
}}
QPushButton#primary:hover {{ background:#1A5FD0; }}
QPushButton#primary:disabled {{
    background:#C7D7F5; border-color:#C7D7F5; color:#FFFFFF;
}}
QPushButton#success {{
    background:#15803D; border:1px solid #15803D; color:#FFFFFF; font-weight:bold;
}}
QPushButton#success:hover {{ background:#12652F; }}
QPushButton#success:disabled {{
    background:#CBD8D0; border-color:#CBD8D0; color:#FFFFFF;
}}
QPushButton#danger {{ color:{C_ERR}; border-color:#F0C9C9; }}
QPushButton#danger:hover {{ background:#FDECEC; border-color:{C_ERR}; }}
QTableWidget {{
    background:#FFFFFF; border:none; color:{C_TEXT}; font-size:12px;
    gridline-color:#EEF1F6; selection-background-color:#E8F1FE;
    selection-color:{C_TEXT}; alternate-background-color:#FFFFFF;
}}
QTableWidget::item {{ padding:2px 6px; }}
QHeaderView::section {{
    background:#F5F7FA; color:{C_SUB}; border:none;
    border-bottom:1px solid #E3E8F0; padding:6px; font-weight:bold;
}}
QComboBox {{
    background:#FFFFFF; border:1px solid #D7DEEA; border-radius:6px;
    padding:3px 6px; color:{C_TEXT};
}}
"""


# ================================================================
# 小工具：只在变化时才写（每帧刷新必须走这里）
# ================================================================
def _set_css(widget, css: str) -> None:
    """只在样式真的变化时才调 setStyleSheet（每帧无脑 set 会触发样式重算，很卡）。"""
    if getattr(widget, "_last_css", None) != css:
        widget.setStyleSheet(css)
        widget._last_css = css


def _set_text(widget, text: str) -> None:
    """只在文本真的变化时才 setText（防布局抖动 → 预览区闪黑）。"""
    if getattr(widget, "_last_text", None) != text:
        widget.setText(text)
        widget._last_text = text


def _add_shadow(widget) -> None:
    """冷色柔影（不用黑色重影、不用发光）。

    ★ 2026-10-19 实测后**默认不再使用**，但保留备用：
      `QGraphicsDropShadowEffect` 会把整张卡片渲到离屏缓冲，
      卡片内任何一处改字/贴图 → **整卡重算阴影**。
      实测：④实时检测卡片 1.8ms → 0.3ms，整页重绘 17.3ms → 8.5ms。
      采集时这些卡片每帧都在刷新，名单卡又是点行/刷新的主交互面，
      多出来的重绘直接变成"卡"。所以改用「白底 + 1px 边框」的平面风格。
    """
    try:
        eff = QGraphicsDropShadowEffect(widget)
        eff.setBlurRadius(14)
        eff.setColor(QColor(96, 118, 175, 28))     # rgba(96,118,175,.11)
        eff.setOffset(0, 2)
        widget.setGraphicsEffect(eff)
    except Exception:
        pass


def _card(title: str, *, shadow: bool = False) -> tuple[QFrame, QVBoxLayout]:
    """一张白底圆角卡片 + 标题（标题下带一条细分隔线）。返回 (卡片, 内容布局)。

    ★ 默认**不加阴影**（2026-10-19 实测）：
      `QGraphicsDropShadowEffect` 会把整张卡片先渲到离屏缓冲，
      卡片里任何子控件改字/贴图 → **整卡重算阴影**。
      实测「④实时检测」卡片 1.8ms → 0.3ms，整页重绘 18.8ms → 7.0ms。
      采集时这些卡片每帧都在刷新，所以只有**基本静止**的大卡片才开阴影。
    """
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(8)
    if title:
        lb = QLabel(title)
        lb.setObjectName("cardTitle")
        lay.addWidget(lb)
        hr = QFrame()
        hr.setObjectName("hr")
        hr.setFixedHeight(1)
        lay.addWidget(hr)
    if shadow:
        _add_shadow(frame)
    return frame, lay


# ================================================================
# 样本槽位（正脸1/2/3 + 左侧脸 + 右侧脸）
# ================================================================
class SampleSlot(QFrame):
    """一个「采到没有」的小格子。采到 → 蓝底 ✓；没采到 → 灰虚线框「空」。"""

    def __init__(self, title: str):
        super().__init__()
        self._filled: bool | None = None
        self.setMinimumHeight(40)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(0)
        self.lb_title = QLabel(title)
        self.lb_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lb_title.setFont(QFont("Microsoft YaHei", 8))
        self.lb_state = QLabel("空")
        self.lb_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lb_state.setFont(QFont("Microsoft YaHei", 9, QFont.Weight.Bold))
        lay.addWidget(self.lb_title)
        lay.addWidget(self.lb_state)
        self.set_filled(False)

    def set_filled(self, filled: bool) -> None:
        filled = bool(filled)
        if self._filled == filled:
            return
        self._filled = filled
        if filled:
            self.setStyleSheet(
                "QFrame{background:#E8F1FE;border:1px solid #1F6FEB;"
                "border-radius:6px;}"
                f"QLabel{{color:{C_INFO};background:transparent;}}")
            self.lb_state.setText("✓")
        else:
            self.setStyleSheet(
                "QFrame{background:#F9FAFB;border:1px dashed #D7DEEA;"
                "border-radius:6px;}"
                f"QLabel{{color:#9CA3AF;background:transparent;}}")
            self.lb_state.setText("空")


# ================================================================
# 「状态」列：画成圆角小标签（比纯色文字更好认，也更像现代后台）
# ================================================================
class StatusPillDelegate(QStyledItemDelegate):
    """把单元格画成「浅色底 + 同色字」的胶囊。

    颜色取自 item 的 `ForegroundRole`（`refresh_roster` 里按状态设的），
    所以这里**不重复定义配色规则**，只是换一种画法。
    """

    def paint(self, painter: QPainter, option: QStyleOptionViewItem,
              index) -> None:
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        brush = index.data(Qt.ItemDataRole.ForegroundRole)
        color = brush.color() if isinstance(brush, QBrush) else QColor(C_MUTED)

        # 选中行有底色，先让基类画一遍背景，免得胶囊浮在透明底上
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else None
        if style is not None:
            style.drawControl(style.ControlElement.CE_ItemViewItem, opt, painter)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = option.rect.adjusted(5, 5, -5, -5)
        if r.width() <= 0 or r.height() <= 0:
            painter.restore()
            return
        bg = QColor(color)
        bg.setAlpha(28)                       # 约 11% 不透明度
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(r), r.height() / 2.0, r.height() / 2.0)
        painter.setPen(color)
        f = QFont(option.font)
        f.setBold(True)
        f.setPointSizeF(max(8.0, f.pointSizeF() - 0.5))
        painter.setFont(f)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


# ================================================================
# ★ 纯函数：SubmitResult → 界面文字（可脱离 Qt 测试）
# ================================================================
def describe_result(r: ES.SubmitResult) -> dict:
    """把 SubmitResult 翻译成界面要显示的文本与颜色/计数。

    返回:
        {
          "gate_text", "gate_color",   # ④ 实时检测：本帧状态（门控/去重/入库…）
          "saved_text",                # ③ 采集进度：`已采 3/5`
          "missing_text",              # ③ 常显：`还缺：正脸×2、左侧脸` / `✅ 已采满`
          "hint_text",                 # ③ 指令：`请向左转头 ←（约 15°）`
          "pose_text",                 # ④ 姿态计数：`正脸 1 · 左 0 · 右 0`
          "counts",                    # 五个槽位用的桶计数
          "accepted", "done",
        }

    ★ `done` 由 **姿态配额** 推导（正脸3+左1+右1），不看 `total_done`：
      旧样本（pose=NULL）占满 5 张时 total 也等于 5，但**不能算完成**。
    """
    code = r.code or ""

    # ── ④ 本帧状态 ────────────────────────────────────────────
    if code == "OK":
        gate_text, gate_color = (r.message or "✅ 已保存"), C_OK
    elif code == "DUP":
        gate_text, gate_color = (r.message or "❌ 与已有样本重复"), C_WARN
    elif code == "NO_FACE":
        gate_text, gate_color = "❌ 未检测到人脸", C_MUTED
    elif code == "MULTI_FACE":
        gate_text, gate_color = (r.message or "❌ 画面中有多张脸"), C_ERR
    elif code in ("G0", "G1", "G2", "G3", "G4", "G5"):
        gate_text = r.message or "❌ 质量不合格"
        if r.action:
            gate_text += f" → {r.action}"
        gate_color = C_ERR
    elif code == "POSE":
        # 过渡带：不是错误，是"正在转"的正常过程
        gate_text, gate_color = (r.message or "↻ 正在转向…稳住这个角度"), C_INFO
    elif code == "POSE_FULL":
        gate_text, gate_color = (r.message or "该姿态已采满"), C_WARN
    elif code == "FULL":
        gate_text, gate_color = (r.message or "✅ 已采满"), C_OK
    elif code == "LEGACY":
        gate_text, gate_color = (r.message or "⚠️ 旧样本占满，无法按新配比补齐"), C_WARN
    elif code == "ERR":
        gate_text, gate_color = (r.message or "❌ 出错了"), C_ERR
    else:
        gate_text, gate_color = "—", C_MUTED

    # ── ③ 进度 / 还缺 / 指令 ──────────────────────────────────
    counts = dict(r.pose_counts or {})
    quota = ES.POSE_QUOTA
    miss = {p: max(0, int(quota.get(p, 0)) - int(counts.get(p, 0)))
            for p in ES.POSE_ORDER}
    done = all(v <= 0 for v in miss.values())

    saved_text = f"已采 {r.total_done}/{r.total_quota}"
    pose_text = (f"正脸 {int(counts.get('front', 0))} · "
                 f"左 {int(counts.get('left', 0))} · "
                 f"右 {int(counts.get('right', 0))}")

    if done:
        missing_text = "✅ 已采满（正脸 3 + 左 1 + 右 1）"
        hint_text = "✅ 已采满，可点「完成录入」"
    else:
        parts = []
        for p in ES.POSE_ORDER:
            n = miss[p]
            if n > 0:
                parts.append(f"{ES.POSE_LABEL[p]}×{n}" if n > 1 else ES.POSE_LABEL[p])
        missing_text = "还缺：" + "、".join(parts)
        hint_text = r.pose_hint or "—"

    return {
        "gate_text": gate_text,
        "gate_color": gate_color,
        "saved_text": saved_text,
        "missing_text": missing_text,
        "hint_text": hint_text,
        "pose_text": pose_text,
        "counts": counts,
        "accepted": bool(r.accepted),
        "done": done,
    }


# ================================================================
# 录入页
# ================================================================
class EnrollPage(QWidget):
    """人脸录入页（学生名单 + 采集面板）。"""

    SLOT_TITLES = ("正脸 1", "正脸 2", "正脸 3", "左侧脸", "右侧脸")

    # 表格列
    COL_NO, COL_NAME, COL_DEPT, COL_SAMPLE, COL_STATUS, COL_OP = range(6)

    def __init__(self, detector: FaceDetector, recognizer: FaceRecognizer,
                 overlay, log_fn, conn=None):
        super().__init__()
        self.detector = detector
        self.recognizer = recognizer
        self.overlay = overlay
        self.log = log_fn

        self.svc: ES.EnrollService | None = None
        self.cap = None
        self.thread: CaptureThread | None = None
        self.open_thread: OpenDeviceThread | None = None

        # 名单用的连接（外部传入则不负责关闭）
        self._conn = conn
        self._own_conn = conn is None
        # 名单缓存 + 当前选中的学号 + 表单模式（selected=只读 / edit=可录入新生）
        self._roster: list[RS.RosterRow] = []
        self._sel_no = ""
        self._mode = "edit"
        self._done = False
        self._filling = False          # 正在填表（屏蔽 selectionChanged 回调）
        self._last_info: dict = {}

        self._build()
        self.refresh_roster()

    # ------------------------------------------------------------ DB
    def _db(self) -> sqlite3.Connection:
        """名单查询用的连接（懒开）。"""
        if self._conn is None:
            self._conn = rdb.connect()
            self._own_conn = True
        return self._conn

    def use_conn(self, conn) -> None:
        """切换名单所用连接（**测试注入** / 多端共享时用）。"""
        if self._own_conn:
            rdb.close(self._conn)
        self._conn = conn
        self._own_conn = False
        self.refresh_roster()

    # ------------------------------------------------------------ UI
    def _build(self) -> None:
        self.setObjectName("enrollPage")
        self.setStyleSheet(_THEME)
        # 低于这个尺寸卡片会被压扁（表单/槽位挤成一团）→ 用最小尺寸兜住
        self.setMinimumSize(1000, 620)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # ── ① 学生名单（主）────────────────────────────────────
        card, v = _card("学生名单")
        head = QHBoxLayout()
        self.lb_tip = QLabel("选中一行 → 打开摄像头 → 按提示转头"
                             "（正脸 3 + 左侧 1 + 右侧 1）")
        self.lb_tip.setObjectName("muted")
        head.addWidget(self.lb_tip)
        head.addStretch()

        self.lb_summary = QLabel("")
        self.lb_summary.setObjectName("muted")
        head.addWidget(self.lb_summary)
        head.addSpacing(8)

        self.btn_add = QPushButton("＋ 添加学生")
        self.btn_add.clicked.connect(self.add_student)
        head.addWidget(self.btn_add)

        # ★ 「导入名单」= 教务给的那份 Excel/CSV，一次导几百人。
        #   这是「学生信息由别人维护」场景下最省事的一个入口 —— 不用手敲。
        self.btn_import = QPushButton("📥 导入名单")
        self.btn_import.setToolTip(
            "从 Excel（.xlsx / .xls）或 CSV 批量导入学生\n"
            "每行 3 列：学号, 姓名, 院系（院系可空）\n"
            "先预览影响面，确认后才写入")
        self.btn_import.clicked.connect(self.import_roster)
        head.addWidget(self.btn_import)

        self.btn_refresh = QPushButton("🔄 刷新")
        self.btn_refresh.setToolTip("重新从数据库读取名单与样本完成度")
        self.btn_refresh.clicked.connect(lambda: self.refresh_roster())
        head.addWidget(self.btn_refresh)
        v.addLayout(head)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["学号", "姓名", "院系", "样本", "状态", "操作"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(170)
        hh = self.table.horizontalHeader()
        for _c in (self.COL_NO, self.COL_NAME, self.COL_SAMPLE,
                   self.COL_STATUS):
            hh.setSectionResizeMode(_c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(self.COL_DEPT, QHeaderView.ResizeMode.Stretch)
        # ★ 操作列放「停用/启用」+「删除」两个按钮：ResizeToContents 只量**表头**
        #   （"操作"两字），会把按钮挤成「删」「停」——必须给固定宽度。
        hh.setSectionResizeMode(self.COL_OP, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(self.COL_OP, 128)
        # 「状态」列画成圆角胶囊（配色取自 item 的前景色）
        self.table.setItemDelegateForColumn(
            self.COL_STATUS, StatusPillDelegate(self.table))
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        v.addWidget(self.table, 1)
        # 名单与下排各占一半：名单能显示 ~11 行（更多就滚动），
        # 同时让摄像头预览够大（转头时用户要能看清自己的姿态）
        outer.addWidget(card, 3)

        # ── 下排四面板 ─────────────────────────────────────────
        row = QHBoxLayout()
        row.setSpacing(10)

        # ② 学生信息
        c1, v1 = _card("① 学生信息")
        c1.setMinimumWidth(214)
        c1.setMaximumWidth(250)
        f1 = QGridLayout()
        f1.setHorizontalSpacing(6)
        f1.setVerticalSpacing(6)
        self.ed_no = QLineEdit()
        self.ed_no.setPlaceholderText("必填，如 2024001")
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("必填")
        self.ed_dept = QLineEdit()
        self.ed_dept.setPlaceholderText("选填")
        for _i, (_t, _w) in enumerate((("学号", self.ed_no),
                                       ("姓名", self.ed_name),
                                       ("院系", self.ed_dept))):
            lb = QLabel(_t)
            lb.setObjectName("muted")
            f1.addWidget(lb, _i, 0)
            f1.addWidget(_w, _i, 1)
        v1.addLayout(f1)

        b1 = QHBoxLayout()
        self.btn_save = QPushButton("保存学生")
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self.save_student)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.cancel_edit)
        b1.addWidget(self.btn_save)
        b1.addWidget(self.btn_cancel)
        v1.addLayout(b1)

        self.lb_mode = QLabel("填写信息后点「保存学生」")
        self.lb_mode.setObjectName("muted")
        self.lb_mode.setWordWrap(True)
        v1.addWidget(self.lb_mode)

        v1.addStretch()
        self.btn_recollect = QPushButton("🗑 重新采集（清空重来）")
        self.btn_recollect.setObjectName("danger")
        self.btn_recollect.setToolTip("清空该生全部样本后重录（档案与考勤保留）")
        self.btn_recollect.clicked.connect(self.recollect)
        v1.addWidget(self.btn_recollect)
        row.addWidget(c1)

        # ③ 摄像头
        c2, v2 = _card("② 摄像头", shadow=False)   # ★ 不挂阴影：预览 30fps 重绘
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("设备"))
        self.cam_combo = QComboBox()
        for i in range(4):
            self.cam_combo.addItem(f"设备 {i}", i)
        self.cam_combo.setFixedWidth(88)
        ctl.addWidget(self.cam_combo)
        self.btn_start = QPushButton("▶ 开始采集")
        self.btn_start.setObjectName("primary")
        self.btn_start.clicked.connect(self.start_capture)
        ctl.addWidget(self.btn_start)
        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.clicked.connect(self.stop_capture)
        ctl.addWidget(self.btn_stop)
        ctl.addStretch()
        v2.addLayout(ctl)

        self.video = QLabel("选中学生 → 点「开始采集」\n\n"
                            "也可以只填学号姓名，用「本地照片」录入")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(320, 200)
        self.video.setStyleSheet(
            "background:#111;color:#888;border:1px solid #E3E8F0;"
            "border-radius:8px;font-size:12px;")
        v2.addWidget(self.video, 1)

        ctl2 = QHBoxLayout()
        self.btn_photo = QPushButton("🖼 本地照片")
        self.btn_photo.setToolTip("用一张已有的照片录入（同样过门控与去重）")
        self.btn_photo.clicked.connect(self.pick_local_photo)
        ctl2.addWidget(self.btn_photo)
        self.chk_mirror = QPushButton("镜像: 开")
        self.chk_mirror.setCheckable(True)
        self.chk_mirror.setChecked(C.UI.MIRROR_PREVIEW)
        self.chk_mirror.setToolTip("照镜子视角。关掉后「向左/右转头」的提示方向会跟着反过来")
        self.chk_mirror.clicked.connect(self._toggle_mirror)
        ctl2.addWidget(self.chk_mirror)
        ctl2.addStretch()
        v2.addLayout(ctl2)
        row.addWidget(c2, 1)

        # ④ 采集进度
        c3, v3 = _card("③ 采集进度")
        c3.setMinimumWidth(252)
        self.lb_who = QLabel("—")
        self.lb_who.setObjectName("who")
        self.lb_who.setWordWrap(True)
        v3.addWidget(self.lb_who)

        self.lb_total = QLabel("已采 0/5")
        self.lb_total.setFont(QFont("Consolas", 12, QFont.Weight.Bold))
        v3.addWidget(self.lb_total)

        grid = QGridLayout()
        grid.setSpacing(5)
        self.slots: list[SampleSlot] = []
        for i, t in enumerate(self.SLOT_TITLES):
            s = SampleSlot(t)
            self.slots.append(s)
            grid.addWidget(s, i // 3, i % 3)
        v3.addLayout(grid)

        self.lb_missing = QLabel("还缺：正脸×3、左侧脸、右侧脸")
        self.lb_missing.setStyleSheet(f"color:{C_WARN};font-weight:bold;font-size:12px;")
        self.lb_missing.setWordWrap(True)
        v3.addWidget(self.lb_missing)

        self.lb_hint = QLabel("—")
        self.lb_hint.setWordWrap(True)
        self.lb_hint.setStyleSheet(f"color:{C_INFO};font-size:12px;")
        v3.addWidget(self.lb_hint)
        v3.addStretch()

        b3 = QHBoxLayout()
        self.btn_finish = QPushButton("✅ 完成录入")
        self.btn_finish.setObjectName("success")
        self.btn_finish.clicked.connect(self.finish_enroll)
        b3.addWidget(self.btn_finish)
        self.btn_abandon = QPushButton("↩ 放弃本次")
        self.btn_abandon.setToolTip("回滚本次新增的样本（原有样本不受影响）")
        self.btn_abandon.clicked.connect(self.abandon_session)
        b3.addWidget(self.btn_abandon)
        v3.addLayout(b3)
        row.addWidget(c3)

        # ⑤ 实时检测
        c4, v4 = _card("④ 实时检测")
        c4.setMinimumWidth(206)
        lb_g = QLabel("本帧状态")
        lb_g.setObjectName("muted")
        v4.addWidget(lb_g)
        self.lb_gate = QLabel("—")
        self.lb_gate.setWordWrap(True)
        v4.addWidget(self.lb_gate)

        lb_p = QLabel("姿态计数")
        lb_p.setObjectName("muted")
        v4.addWidget(lb_p)
        self.lb_pose = QLabel("正脸 0 · 左 0 · 右 0")
        self.lb_pose.setFont(QFont("Consolas", 10))
        v4.addWidget(self.lb_pose)

        v4.addStretch()
        self.fps_label = QLabel("FPS --")
        f = QFont()
        f.setBold(True)
        self.fps_label.setFont(f)
        v4.addWidget(self.fps_label)
        row.addWidget(c4)

        outer.addLayout(row, 3)

        self.fps_timer = QTimer(self)
        self.fps_timer.setInterval(C.UI.FPS_INTERVAL_MS)
        self.fps_timer.timeout.connect(self._refresh)

        self.btn_stop.setEnabled(False)
        self.btn_finish.setEnabled(False)
        self.btn_abandon.setEnabled(False)
        self._sync_buttons()

    # ------------------------------------------------------------ 名单
    def refresh_roster(self, *, select_no: str | None = None) -> None:
        """从库里重读名单并刷表格。`select_no` 指定要选中的学号。"""
        try:
            rows = RS.list_roster(self._db())
        except Exception as exc:
            self.log(f"⚠️ 读取学生名单失败：{exc}")
            rows = []
        self._roster = rows
        keep = self._sel_no if select_no is None else select_no

        self._filling = True
        try:
            self.table.setRowCount(0)
            for r in rows:
                self._append_row(r)
        finally:
            self._filling = False

        if keep:
            self._select_no(keep)
        self._update_summary()
        self._sync_buttons()

    def _update_summary(self) -> None:
        """名单右上角的「共 N 人 · 已满 x · 旧版 y · 未采集 z」。"""
        rows = self._roster
        n = len(rows)
        done = sum(1 for r in rows if r.is_complete)
        legacy = sum(1 for r in rows if r.is_legacy)
        empty = sum(1 for r in rows if r.n_total == 0)
        off = sum(1 for r in rows if not r.is_active)
        text = (f"共 {n} 人 · 已满 {done} · 旧版 {legacy} · 未采集 {empty}")
        if off:
            text += f" · 已停用 {off}"
        _set_text(self.lb_summary, text)

    def _append_row(self, r: RS.RosterRow) -> None:
        i = self.table.rowCount()
        self.table.insertRow(i)
        cells = (r.student_no, r.name, r.dept or "—",
                 r.sample_text, r.status_text, "")
        for c, text in enumerate(cells):
            if c == self.COL_OP:
                break
            it = QTableWidgetItem(text)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            if c in (self.COL_SAMPLE, self.COL_STATUS):
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            # 停用的人整行置灰（状态列除外 —— 它有自己的胶囊配色）
            if not r.is_active and c != self.COL_STATUS:
                it.setForeground(QBrush(QColor(RS.C_MUTED)))
            self.table.setItem(i, c, it)
        self.table.item(i, self.COL_STATUS).setForeground(
            QBrush(QColor(r.status_color)))
        if r.is_complete:
            f = QFont()
            f.setBold(True)
            self.table.item(i, self.COL_SAMPLE).setFont(f)

        self.table.setCellWidget(i, self.COL_OP, self._op_cell(r))

    def _op_cell(self, r: RS.RosterRow) -> QWidget:
        """操作列：「停用/启用」+「删除（彻底）」。

        ★ 按钮状态**逐格定义**（这个做法借自另一套方案的「权限矩阵」）——
          不凭感觉写 if，而是把「行处于什么状态 → 哪个按钮能点」列成表：

            | 行状态            | 停用/启用 | 删除 |
            |------------------|----------|------|
            | 启用中             | 「停用」可用 | 可用 |
            | 已停用             | 「启用」可用 | 可用 |
            | **本行正在采集中**   | 灰        | 灰   |

          采集中为什么两个都禁：服务还在往这个人身上写样本，
          中途改状态 / 删档案会让"样本属于谁"变得不确定。
        """
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)

        capturing = (self.svc is not None and self.svc.active
                     and self.svc.student_no == r.student_no)

        btn_state = QPushButton("停用" if r.is_active else "启用")
        btn_state.setFixedHeight(24)
        btn_state.setToolTip(
            "停用：不再参与识别，人脸样本与考勤记录全部保留，可随时恢复"
            if r.is_active else
            "启用：重新参与识别（前提是他还有人脸样本）")
        btn_state.setEnabled(not capturing)
        btn_state.clicked.connect(
            lambda _=False, no=r.student_no: self.toggle_active(no))

        btn_del = QPushButton("删除")
        btn_del.setObjectName("danger")
        btn_del.setFixedHeight(24)
        btn_del.setToolTip("彻底删除：档案 + 人脸样本 + 考勤记录，不可撤销")
        btn_del.setEnabled(not capturing)
        btn_del.clicked.connect(
            lambda _=False, no=r.student_no: self.delete_person(no))

        lay.addWidget(btn_state)
        lay.addWidget(btn_del)
        return box

    def toggle_active(self, student_no: str) -> None:
        """停用 / 启用一名学生（**软删除，可逆**）。

        ★ 与「删除」的区别是本项目最重要的一条数据语义：
            停用 = 不参与识别（gallery 只加载 active），样本/照片/考勤**全保留**；
            删除 = 连考勤一起级联删，不可撤销。

          为什么默认应该是「停用」：如果"删学生"顺手把考勤删了，
          那么有名单维护权的人就**间接拥有了删除考勤历史的权力** ——
          那是审计事故。转学/休学/毕业/换人，都该停用。
        """
        row = self._row_of(student_no)
        if row is None:
            return
        if self.svc is not None and self.svc.active \
                and self.svc.student_no == student_no:
            self._warn("正在采集中", "请先完成或停止当前采集，再改变启用状态。")
            return

        if row.is_active:
            if not self._confirm(
                    "停用学生",
                    f"将停用【{row.name}（{row.student_no}）】：\n\n"
                    "· 他/她将**不再被识别**（识别时会被跳过）\n"
                    f"· 人脸样本 {row.n_total} 张、考勤 {row.n_attendance} 条"
                    "**全部保留**\n"
                    "· 随时可以点「启用」恢复\n\n确定停用？"):
                return
            try:
                PA.disable_person(self._db(), student_no)
            except Exception as exc:
                self._warn("停用失败", str(exc))
                return
            self.log(f"⏸ 已停用 {row.name}（{row.student_no}）："
                     "不再参与识别，样本与考勤保留")
        else:
            try:
                PA.enable_person(self._db(), student_no)
            except Exception as exc:
                self._warn("启用失败", str(exc))
                return
            if row.n_total == 0:
                self.log(f"▶ 已启用 {row.name}（{row.student_no}）："
                         "但还没有人脸样本，请先采集")
            else:
                self.log(f"▶ 已启用 {row.name}（{row.student_no}）：重新参与识别")

        self.refresh_roster(select_no=student_no)

    def _row_of(self, student_no: str) -> RS.RosterRow | None:
        for r in self._roster:
            if r.student_no == student_no:
                return r
        return None

    def _row_index(self, student_no: str) -> int:
        for i, r in enumerate(self._roster):
            if r.student_no == student_no:
                return i
        return -1

    def _selected_row(self) -> RS.RosterRow | None:
        idx = self.table.currentRow()
        if idx < 0 or idx >= len(self._roster):
            return None
        # 只认"整行被选中"的情况（避免刚删行时的悬空 currentRow）
        if not self.table.selectionModel().isRowSelected(idx):
            return None
        return self._roster[idx]

    def _select_no(self, student_no: str) -> None:
        idx = self._row_index(student_no)
        if idx < 0:
            return
        self._filling = True
        try:
            self.table.selectRow(idx)
        finally:
            self._filling = False
        self._mode = "selected"
        self._sel_no = student_no
        row = self._row_of(student_no)
        if row is not None:
            self._fill_form(row)

    def _on_selection_changed(self) -> None:
        if self._filling:
            return
        row = self._selected_row()

        # 采集进行中：不允许切到别人（否则界面显示与实际采集对象不一致）
        if self.svc is not None and self.svc.active:
            if row is None or row.student_no != self.svc.student_no:
                self._warn("正在采集中",
                           "当前正在为别人采集样本。\n\n"
                           "请先点「✅ 完成录入」或「■ 停止」，再切换学生。")
                self._select_no(self.svc.student_no)
                return

        if row is None:
            self._sel_no = ""
            if self._mode == "selected":
                self._mode = "edit"
                self._clear_form()
                self.lb_mode.setText("填写信息后点「保存学生」")
        else:
            self._mode = "selected"
            self._sel_no = row.student_no
            self._fill_form(row)
            self.lb_mode.setText(f"已选中：{row.name}（{row.student_no}）"
                                 f"　{row.sample_text}")
        self._sync_buttons()

    def _fill_form(self, row: RS.RosterRow) -> None:
        for w, val in ((self.ed_no, row.student_no), (self.ed_name, row.name),
                       (self.ed_dept, row.dept)):
            if w.text() != val:
                w.setText(val)
            w.setReadOnly(True)

    def _clear_form(self) -> None:
        for w in (self.ed_no, self.ed_name, self.ed_dept):
            w.clear()
            w.setReadOnly(False)

    # ------------------------------------------------------------ 按钮态
    def _sync_buttons(self) -> None:
        active = self.svc is not None and self.svc.active
        opening = self.open_thread is not None
        running = active or self.thread is not None or opening
        sel = self._selected_row()

        self.btn_start.setEnabled((not running)
                                  and (sel is not None or self._mode == "edit"))
        self.btn_stop.setEnabled(running)
        self.btn_photo.setEnabled(not running)
        self.btn_add.setEnabled(not running)
        self.btn_import.setEnabled(not running)
        self.btn_refresh.setEnabled(not running)
        self.btn_save.setEnabled(self._mode != "selected" and not running)
        self.btn_cancel.setEnabled(self._mode != "selected" and not running)
        self.btn_recollect.setEnabled(sel is not None and not running)
        self.btn_abandon.setEnabled(active)
        self.btn_finish.setEnabled(bool(self._done) and active)

        editable = (self._mode != "selected") and not running
        for w in (self.ed_no, self.ed_name, self.ed_dept):
            w.setReadOnly(not editable)

    # ------------------------------------------------------------ 新增 / 删除
    def add_student(self) -> None:
        if self.svc is not None and self.svc.active:
            self._warn("正在采集中", "请先完成或停止当前采集，再添加学生。")
            return
        self._mode = "edit"
        self._sel_no = ""
        self._filling = True
        try:
            self.table.clearSelection()
        finally:
            self._filling = False
        self._clear_form()
        self.lb_mode.setText("新增学生：填写学号 / 姓名 / 院系 → 点「保存学生」")
        self.lb_tip.setText("填完点「保存学生」→ 选中该行 → 点「开始采集」")
        self.ed_no.setFocus()
        self._sync_buttons()

    def save_student(self) -> None:
        form = self._read_form()
        if form is None:
            return
        no, name, dept = form
        try:
            PA.add_person(self._db(), no, name, dept)
        except sqlite3.IntegrityError:
            self._warn("学号已存在",
                       f"{no} 已在名单里。\n\n"
                       "若只是想重新采集，请选中该行点「🗑 重新采集」。")
            return
        except ValueError as exc:
            self._warn("信息不全", str(exc))
            return
        except Exception as exc:
            self._warn("保存失败", str(exc))
            return
        self.log(f"🆕 已添加学生：{name}（{no}）")
        self.lb_mode.setText(f"已保存：{name}（{no}），可以开始采集了")
        self.lb_tip.setText("选中一行 → 打开摄像头 → 按提示转头"
                            "（正脸 3 + 左侧 1 + 右侧 1）")
        self._mode = "selected"
        self.refresh_roster(select_no=no)
        self._sync_buttons()

    def cancel_edit(self) -> None:
        self._mode = "edit"
        self._sel_no = ""
        self._filling = True
        try:
            self.table.clearSelection()
        finally:
            self._filling = False
        self._clear_form()
        self.lb_mode.setText("填写信息后点「保存学生」")
        self._sync_buttons()

    def delete_person(self, student_no: str) -> None:
        """**彻底删除**学生：档案 + 人脸样本 + 照片 + **考勤记录**，不可撤销。

        ★ 日常场景（转学/休学/毕业/换人）应该用「停用」，不是这里。
          确认文案里必须先把这条说清楚 —— 否则用户会顺手把考勤一起删掉。
        """
        row = self._row_of(student_no)
        if row is None:
            return
        if not self._confirm(
                "彻底删除学生",
                f"将**彻底删除**【{row.name}（{row.student_no}）】：\n\n"
                f"· 人脸样本 {row.n_total} 张\n"
                f"· 打卡记录 {row.n_attendance} 条  ← 会一起消失\n\n"
                "⚠️ 如果只是想让他暂时不被识别：\n"
                "   请点「停用」—— 样本和考勤都会保留，随时可恢复。\n\n"
                "照片会先备份到 face_data/_deleted/（可找回），"
                "但数据库记录删除后不可撤销。\n\n确定彻底删除？"):
            return
        if self.svc is not None and self.svc.active \
                and self.svc.student_no == student_no:
            self.stop_capture()
        try:
            rep = PA.delete_forever(self._db(), student_no)
        except Exception as exc:
            self._warn("删除失败", str(exc))
            return
        if rep is None:
            self._warn("删除失败", "该学生已不在库里（可能被其它端删掉了）。")
            self.refresh_roster()
            return
        self.log(f"🗑 已删除 {rep.name}（{rep.student_no}）："
                 f"{rep.n_samples} 张样本、{rep.n_attendance} 条考勤"
                 + (f"，照片备份到 {rep.backup_dir}" if rep.backup_dir else ""))
        self._mode = "edit"
        self._sel_no = ""
        self._clear_form()
        self.refresh_roster()
        self._sync_buttons()

    def recollect(self) -> None:
        """清空该生全部样本（保留档案与考勤），用于按新配比重录。"""
        row = self._selected_row()
        if row is None:
            self._warn("没有选中学生", "请先在名单里选中一行。")
            return
        if row.n_total == 0:
            self._info("无需重采", f"{row.name} 还没有样本，直接点「▶ 开始采集」即可。")
            return
        if self.svc is not None and self.svc.active:
            self.stop_capture()
        if not self._confirm(
                "重新采集",
                f"将清空【{row.name}（{row.student_no}）】的 {row.n_total} 张人脸样本"
                f"（{'含旧版样本 ' + str(row.n_unlabeled) + ' 张，' if row.n_unlabeled else ''}"
                "档案与考勤保留）。\n\n照片会备份到 face_data/_deleted/。\n"
                "之后请重新采集 正脸3 + 左1 + 右1。\n\n确定清空？"):
            return
        try:
            n, bak = RS.clear_samples(self._db(), row.student_no)
        except Exception as exc:
            self._warn("清空失败", str(exc))
            return
        self.log(f"🗑 已清空 {row.name}（{row.student_no}）的 {n} 张样本"
                 + (f"，照片备份到 {bak}" if bak else ""))
        self.refresh_roster(select_no=row.student_no)
        self._mode = "selected"
        self._sel_no = row.student_no
        idx = self._row_index(row.student_no)
        if idx >= 0:
            self.table.selectRow(idx)
        self._sync_buttons()

    # ------------------------------------------------------------ 表单
    def _read_form(self, *, warn: bool = True) -> tuple[str, str, str] | None:
        """读表单。校验失败返回 None。

        ★ `warn` 默认 True（真人操作时弹窗提醒）；**测试时必须传 warn=False**，
          因为 QMessageBox 在 offscreen/无头环境会阻塞，把自检脚本挂死（A3-19）。
        """
        no = self.ed_no.text().strip()
        name = self.ed_name.text().strip()
        dept = self.ed_dept.text().strip()
        if not no or not name:
            if warn:
                self._warn("信息不全", "学号和姓名都是必填的。")
            return None
        return no, name, dept

    def _target_form(self) -> tuple[str, str, str] | None:
        """当前采集对象：优先「选中的学生」，否则用表单里填的（新建）。"""
        if self._mode == "selected" and self._sel_no:
            row = self._row_of(self._sel_no)
            if row is not None:
                return row.student_no, row.name, row.dept or ""
        return self._read_form()

    def _warn(self, title: str, text: str) -> None:
        """弹警告。所有弹窗走这里，便于测试时整体替换掉。"""
        QMessageBox.warning(self, title, text)

    def _info(self, title: str, text: str) -> None:
        QMessageBox.information(self, title, text)

    def _confirm(self, title: str, text: str) -> bool:
        """二次确认。测试可整体替换为 lambda t, m: True。"""
        res = QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return res == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------ 导入名单
    def _ask_import_mode(self, n_exist: int) -> str:
        """预览后问：已存在的学号怎么处理？返回 update / skip / ""（取消）。

        单独一个方法（而不是塞进 `_confirm`）是为了让自检能整体替换它 ——
        三按钮的 QMessageBox 在无头环境会阻塞。
        """
        box = QMessageBox(self)
        box.setWindowTitle("导入名单")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"有 {n_exist} 个学号已经存在，怎么处理？")
        box.setInformativeText(
            "「更新」只改姓名/院系 —— 不动人脸样本，也不改启用状态；\n"
            "「跳过」保持原样。")
        b_up = box.addButton("更新姓名/院系", QMessageBox.ButtonRole.AcceptRole)
        b_skip = box.addButton("跳过这些", QMessageBox.ButtonRole.ActionRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is b_up:
            return PA.MODE_UPDATE
        if clicked is b_skip:
            return PA.MODE_SKIP
        return ""

    def import_roster(self) -> None:
        """从 **Excel / CSV** 批量导入学生名单。

        流程：选文件 → **dry_run 预览**（新增/更新/跳过/错误）→ 确认 → 真写。

        "先预览再写"是这里唯一重要的设计：导入是批量操作，
        不预览就没法在写库之前发现"选错文件了"。
        """
        if self.svc is not None and self.svc.active:
            self._warn("正在采集中", "请先完成或停止当前采集，再导入名单。")
            return
        # ★ 过滤器必须**真的包含用户手里的扩展名**。
        #   之前只写 "*.csv"，后来漏了 "*.xls" —— 每次都表现为"只有文件夹"：
        #   文件对话框不列出的文件，在用户眼里等于不存在。
        path, _ = QFileDialog.getOpenFileName(
            self, "选择名单文件（Excel 或 CSV）", "",
            "Excel / CSV (*.xlsx *.xlsm *.xls *.csv *.txt);;"
            "Excel 工作簿 (*.xlsx *.xlsm *.xls);;"
            "CSV 文件 (*.csv *.txt);;"
            "所有文件 (*)")
        if not path:
            return

        db = self._db()
        try:
            preview = PA.import_roster(db, path, dry_run=True)
        except Exception as exc:
            self._warn("读取失败",
                       f"{exc}\n\n"
                       "支持的格式：\n"
                       "  · Excel 新格式（.xlsx）—— 直接选\n"
                       "  · Excel 旧格式（.xls）—— 直接选（含网页表格导出的）\n"
                       "  · CSV（.csv/.txt，UTF-8 或 GBK）\n\n"
                       "每行 3 列：`学号, 姓名, 院系`（院系可空，可以有表头）")
            return
        if preview.total == 0:
            self._warn("没有读到数据",
                       "文件里没有有效行。\n\n"
                       "需要至少 2 列：第 1 列学号、第 2 列姓名（第 3 列院系可空）。\n"
                       "如果表的前几行是标题，程序会自动跳过，但标题必须只有 1 列有内容。")
            return

        detail = ""
        errs = preview.error_rows()[:3]
        if errs:
            detail = "\n\n有问题的行（前 3 条）：\n" + "\n".join(
                f"  第 {e.line} 行：{e.message}" for e in errs)

        mode = PA.MODE_SKIP
        if preview.skipped > 0:
            mode = self._ask_import_mode(preview.skipped)
            if not mode:
                return
        elif not self._confirm("导入名单",
                               f"{preview.summary()}{detail}\n\n确定导入？"):
            return

        try:
            rep = PA.import_roster(db, path, mode=mode)
        except Exception as exc:
            self._warn("导入失败", str(exc))
            return

        self.log(f"📥 {rep.summary()}（{Path(path).name}）")
        self.refresh_roster()
        if rep.errors:
            self._warn("部分行未导入", rep.summary() + detail)

    # ★ code → 「用户能照着做的事」的建议（弹窗用，要具体、可执行）
    _NO_SAMPLE_ADVICE = {
        "NO_FACE": "没检测到人脸 → 请坐正、把脸完整放进画面中间",
        "MULTI_FACE": "画面里有多张脸 → 请确保只有你一个人",
        "G0": "光照不合格 → 请开灯，或换个不逆光的位置",
        "G1": "脸太小 → 请坐近一些（脸宽要够 80px）",
        "G2": "画面模糊 → 请稳住身体、擦净镜头",
        "G3": "侧脸倾角过大 → 请正对摄像头再录",
        "G4": "面部姿态异常 → 请把头摆正",
        "G5": "检测置信度不足 → 请把脸摆正、离镜头稍近",
        "DUP": "每一帧都和刚存的样本重复 → 请轻微变个角度/表情，别一直保持同一姿势",
        "POSE": "一直停在转向的中间 → 请直接转到位（约 15°），不要停在半路",
        "POSE_FULL": "某个姿态已采满 → 请换别的姿态（界面写着还缺什么）",
        "FULL": "样本已达上限 → 如需重录请先点「重新采集」",
        "LEGACY": "库里是旧样本（无姿态标记）→ 请点「重新采集」按新配比重录",
        "ERR": "处理出错 → 请看左侧日志里的具体报错",
    }

    def _explain_no_sample(self, counts: dict) -> str:
        """把逐帧统计翻译成「为什么一张都没进 + 该怎么办」。"""
        if not counts:
            return ("一张都没录进去。\n\n"
                    "而且一帧都没提交成功 —— 请确认点「开始采集」后摄像头"
                    "确实出画面了（右下角 FPS 有数字）。")
        total = sum(counts.values())
        items = sorted(counts.items(), key=lambda kv: -kv[1])
        lines = [f"共提交 {total} 帧，一张都没存下。按拦截次数排序：", ""]
        for code, n in items:
            if n <= 0:
                continue
            pct = 100.0 * n / total
            advice = self._NO_SAMPLE_ADVICE.get(code, "")
            lines.append(f"· {advice or code}   （{n} 帧，{pct:.0f}%）")
        top_code = items[0][0]
        lines += ["", "最可能的原因在上面第一条，按它的建议调整后重试。"]
        if top_code in ("G1", "G5", "G2"):
            lines.append("提示：脸占画面太小时最容易同时触发这三项。")
        return "\n".join(lines)

    # ------------------------------------------------------------ 采集
    def start_capture(self) -> None:
        """开摄像头并进入采集。"""
        if self.thread is not None or self.open_thread is not None:
            if self.svc is not None and self.svc.active:
                self._warn(
                    "正在采集中",
                    "当前正在为一个人采集样本。\n\n"
                    "要换人请先点「✅ 完成录入」（或「■ 停止」）结束本次，"
                    "再选中下一个学生。\n\n已采到的样本会保留，不会被清掉。")
            return
        form = self._target_form()
        if form is None:
            return
        # ★ 停用的人不能采集 —— 他都不参与识别了，采了也进不了 gallery。
        #   必须先「启用」再采（这也让"停用"的状态更符合直觉）。
        if self._mode == "selected" and self._sel_no:
            _row = self._row_of(self._sel_no)
            if _row is not None and not _row.is_active:
                self._warn(
                    "该学生已停用",
                    f"{_row.name}（{_row.student_no}）当前是「已停用」状态。\n\n"
                    "停用的人不参与识别，采集样本没有意义。\n\n"
                    "要为他/她采集，请先在名单里点该行的「启用」。")
                return
        # 上一次可能只点了「停止」而服务仍 active —— 先收尾，避免串人
        if self.svc is not None and self.svc.active:
            self.svc.abort()
            self.svc = None
        if not self._begin_service(form):
            return

        index = self.cam_combo.currentData()
        self.overlay.show_message("正在打开摄像头")
        self.log(f"打开设备 {index} …")
        self.open_thread = OpenDeviceThread(index, fast=True)
        self.open_thread.done.connect(self._on_opened)
        self.open_thread.start()
        self._sync_buttons()

    def _begin_service(self, form) -> bool:
        no, name, dept = form
        try:
            self.svc = ES.EnrollService(detector=self.detector,
                                        recognizer=self.recognizer)
            self.svc.mirror_preview = bool(self.chk_mirror.isChecked())
            pid, created = self.svc.begin(no, name, dept)
        except Exception as exc:
            self._warn("无法开始", str(exc))
            self.svc = None
            return False

        existing = 0 if created else feature_repo.count(self.svc.conn, pid)
        if created:
            self.log(f"🆕 新建：{name}（{no}）")
        else:
            self.log(f"ℹ️ {no} 已存在，继续采集（已有 {existing} 张）")
            if existing >= C.Recognize.MAX_SAMPLES:
                self._info(
                    "样本已满",
                    f"{no} 已有 {existing} 张样本（上限 {C.Recognize.MAX_SAMPLES}）。\n"
                    "本次采集不会存入新样本。\n\n"
                    "要按「正脸3 + 左1 + 右1」重录，请先点「🗑 重新采集」。")

        # 名单刷新 + 选中该生（新人也会立刻出现在表里）
        self._mode = "selected"
        self._sel_no = no
        self._done = False
        self.refresh_roster(select_no=no)
        self._update_slots({})
        self.lb_who.setText(f"正在采集：{name}（{no}）")
        self.lb_mode.setText(f"已选中：{name}（{no}）")
        self.apply_result(self.svc.last_result)
        self._sync_buttons()
        return True

    def _on_opened(self, cap, profile) -> None:
        self.open_thread = None
        if cap is None:
            self.overlay.stop()
            self._sync_buttons()
            self._warn(
                "打开失败",
                "无法打开摄像头。\n\n"
                "你仍可以用「🖼 本地照片」录入。\n\n"
                "排查：\n"
                " 1. 是否被微信 / 钉钉 / Zoom 占用\n"
                " 2. 换一个设备 index")
            return
        self.cap = cap
        self.log(f"✅ {profile.resolution}  {profile.backend}")
        self.thread = CaptureThread(cap, self._process, target_fps=30,
                                    mirror=self.chk_mirror.isChecked())
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.failed.connect(self._on_failed)
        self.thread.start()
        self.fps_timer.start()
        self._sync_buttons()

    def _toggle_mirror(self) -> None:
        on = self.chk_mirror.isChecked()
        self.chk_mirror.setText("镜像: " + ("开" if on else "关"))
        if self.thread is not None:
            self.thread.set_mirror(on)
        if self.svc is not None:
            # ★ 提示的左右方向跟着镜像走（判定用画面坐标，方向必须反过来）
            self.svc.mirror_preview = bool(on)
            self.apply_result(self.svc.last_result)

    # ------------------------------------------------------------ 帧处理
    def _process(self, frame):
        """工作线程：检测 + 提交 service + 画框（提特征 10ms 级，不能放 UI 线程）。"""
        H, W = frame.shape[:2]
        pw = C.UI.PREVIEW_WIDTH
        if W > pw:
            s = pw / W
            work = cv2.resize(frame, (int(pw), int(H * s)),
                              interpolation=cv2.INTER_AREA)
        else:
            work = frame

        faces = self.detector.detect(work)
        n = 0 if faces is None else len(faces)

        r = None
        if self.svc is not None and self.svc.active:
            # 复用已检测结果，避免 service 内部再检测一次
            r = self.svc.submit_frame(work, faces)

        good_flags, labels = [], []
        best_w = 0.0
        for row in (faces if faces is not None else []):
            fw = float(row[2])
            best_w = max(best_w, fw)
            good_flags.append(n == 1)
            labels.append("" if n == 1 else "!")
        canvas = self.detector.draw(work, faces, good_flags=good_flags, labels=labels)
        canvas = self.detector.draw_face_size_bar(canvas, best_w)
        draw_hud(canvas, 0.0, n, self._hud_text())
        return canvas, {"faces": n, "_result": r}

    def _hud_text(self) -> str:
        if self.svc is None or not self.svc.active:
            return "未开始"
        return f"录入 {self.svc.total_saved}/{ES.TOTAL_QUOTA}"

    def _on_frame(self, frame, info) -> None:
        if self.overlay.isVisible():
            self.overlay.stop()
        # 控件无有效尺寸 / 缩放为空时不 setPixmap（空 pixmap 会清成深色背景）
        size = self.video.size()
        pm = bgr_to_qpixmap(frame, 0)
        if (pm is not None and not pm.isNull()
                and size.width() > 1 and size.height() > 1):
            scaled = pm.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
            if not scaled.isNull():
                self.video.setPixmap(scaled)
        self._last_info = info
        r = info.get("_result")
        if r is not None:
            self.apply_result(r)

    def _on_failed(self, msg: str) -> None:
        self.log("❌ " + msg)
        self.stop_capture()

    # ------------------------------------------------------------ 渲染
    def apply_result(self, r: ES.SubmitResult) -> None:
        """把 SubmitResult 渲染到界面。可脱离摄像头单独调用（便于测试）。"""
        d = describe_result(r)

        _set_text(self.lb_gate, d["gate_text"])
        _set_css(self.lb_gate, f"color:{d['gate_color']};font-weight:bold;")
        _set_text(self.lb_total, d["saved_text"])
        _set_text(self.lb_missing, d["missing_text"])
        _set_text(self.lb_hint, d["hint_text"])
        _set_text(self.lb_pose, d["pose_text"])
        self._update_slots(d["counts"])

        if self.svc is not None and self.svc.active:
            _set_text(self.lb_who,
                      f"正在采集：{self.svc.name}（{self.svc.student_no}）")
            self.btn_abandon.setEnabled(True)

        self._done = bool(d["done"])
        self.btn_finish.setEnabled(self._done and self.svc is not None
                                   and self.svc.active)

        if d["accepted"]:
            self._refresh_current_row()

    def _update_slots(self, counts: dict) -> None:
        c = counts or {}
        nf = int(c.get("front", 0))
        nl = int(c.get("left", 0))
        nr = int(c.get("right", 0))
        for i in range(3):
            self.slots[i].set_filled(i < nf)
        self.slots[3].set_filled(nl > 0)
        self.slots[4].set_filled(nr > 0)

    def _refresh_current_row(self) -> None:
        """只刷当前那一行的「样本/状态」（入库帧才调，别每帧查库）。"""
        if self.svc is None or not self.svc.active:
            return
        row = self._row_of(self.svc.student_no)
        if row is None:
            return
        pc = self.svc.pose_counts
        tmp = RS.RosterRow(
            person_id=row.person_id, student_no=row.student_no, name=row.name,
            dept=row.dept,
            n_front=int(pc.get("front", 0)), n_left=int(pc.get("left", 0)),
            n_right=int(pc.get("right", 0)), n_unlabeled=row.n_unlabeled,
            n_attendance=row.n_attendance)
        idx = self._row_index(row.student_no)
        if idx < 0:
            return
        it_sample = self.table.item(idx, self.COL_SAMPLE)
        it_status = self.table.item(idx, self.COL_STATUS)
        if it_sample is not None:
            it_sample.setText(tmp.sample_text)
            f = QFont()
            f.setBold(tmp.is_complete)
            it_sample.setFont(f)
        if it_status is not None:
            it_status.setText(tmp.status_text)
            it_status.setForeground(QBrush(QColor(tmp.status_color)))

    def _refresh(self) -> None:
        info = self._last_info or {}
        self.fps_label.setText(f"FPS {info.get('fps', 0.0):5.1f}")

    # ------------------------------------------------------------ 结束
    def finish_enroll(self) -> None:
        """完成录入：保留样本，结束会话。"""
        if self.svc is None or not self.svc.active:
            return
        kept = self.svc.total_saved
        summary = self.svc.summarize_rejections()
        counts = self.svc.code_counts
        self.svc.finish()
        self.svc = None
        self.stop_capture()
        if kept > 0:
            self._info("完成", f"共保存 {kept} 张样本。")
            self.log(f"✅ 录入完成，共 {kept} 张")
            if summary:
                self.log(f"　帧统计：{summary}")
        else:
            detail = self._explain_no_sample(counts)
            self._warn("没有样本", detail)
            self.log("⚠️ 没有样本：" + detail.replace("\n", " "))

    def abandon_session(self) -> None:
        """放弃本次录入：**只回滚本次新增**的样本（原有样本不受影响）。"""
        if self.svc is None or not self.svc.active:
            return
        no, name, n_new = self.svc.student_no, self.svc.name, self.svc.new_saved
        if n_new > 0 and not self._confirm(
                "放弃本次录入",
                f"将回滚本次为【{name}（{no}）】新增的 {n_new} 张样本"
                "（照片移到 _deleted/ 备份）。\n\n"
                f"该生原有样本不受影响。\n\n确定放弃？"):
            return
        n = self.svc.abort_rollback()
        self.svc = None
        self.stop_capture()
        self.log(f"↩ 已放弃本次录入，回滚 {n} 张样本")

    def _stop_camera(self) -> None:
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

    def stop_capture(self) -> None:
        """停止采集：**必须同时结束服务**（否则下一个人一进画面就被录进上一个库）。"""
        self._stop_camera()
        if self.svc is not None and self.svc.active:
            self.svc.abort()
            self.svc = None

        # 回到「未选择」状态：表单解锁，方便直接录下一个人
        self._mode = "edit"
        self._sel_no = ""
        self._filling = True
        try:
            self.table.clearSelection()
        finally:
            self._filling = False
        self._clear_form()
        self._update_slots({})
        self._done = False
        self.btn_finish.setEnabled(False)
        self.btn_abandon.setEnabled(False)
        self.lb_who.setText("—")
        self.lb_missing.setText("选中一行开始采集")
        self.lb_hint.setText("—")
        self.lb_mode.setText("填写信息后点「保存学生」")
        self.fps_label.setText("FPS --")
        self._last_info = {}
        self.refresh_roster()
        self._sync_buttons()

    def close_service(self) -> None:
        """窗口关闭时调用：放弃未完成的录入（已入库样本保留）。"""
        if self.svc is not None and self.svc.active:
            self.svc.abort()
            self.svc = None
        self._stop_camera()
        if self._own_conn:
            rdb.close(self._conn)
            self._conn = None

    # ------------------------------------------------------------ 本地照片
    def pick_local_photo(self) -> None:
        """用本地照片录入（无需摄像头）。"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择照片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not path:
            return
        if self.svc is None or not self.svc.active:
            form = self._target_form()
            if form is None:
                return
            if not self._begin_service(form):
                return
        r = self.svc.submit_image_file(path)
        self.apply_result(r)
        self.log(f"🖼 {Path(path).name}: {r.message}")
