"""人脸识别系统 · 主程序（PyQt6）

用法：python app.py

三个功能页签：检测 / 录入 / 识别
当前阶段（M4）：三页均可用（检测 · 录入 · 识别打卡）。

设计依据：人脸识别系统_设计方案.md 8.2 节
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

import face_metrics as metrics
from capture import CaptureThread, OpenDeviceThread
from core import config as C
from core.detector import FaceDetector, draw_hud
from core.quality_gate import evaluate
from core.recognizer import FaceRecognizer
from enroll_page import EnrollPage
from image_utils import bgr_to_qpixmap, load_image
from loading import LoadingOverlay
from recognize_page import RecognizePage


# ============================================================
# 检测页
# ============================================================
class DetectPage(QWidget):
    """实时检测 + 5 关键点 + 质量指标 + 图片上传检测。"""

    # 当前帧没有可用指标时的占位（保持高度稳定，避免面板跳动）
    _EMPTY_METRICS = (
        "清晰度   :        —\n"
        "亮度     :        —\n"
        "对比度   :        —\n"
        "色温 R/B :        —\n"
        "脸宽     :        —\n"
        "眼睛倾角 :        —\n"
        "鼻偏比例 :        —\n"
        "置信度   :        —")

    def __init__(self, detector: FaceDetector, overlay: LoadingOverlay,
                 log_fn):
        super().__init__()
        self.detector = detector
        self.overlay = overlay
        self.log = log_fn
        self.cap = None
        self.profile = None
        self.thread: CaptureThread | None = None
        self.open_thread: OpenDeviceThread | None = None
        self.sampler_total = 0
        self.sampler_valid = 0
        self._last_info: dict = {}
        self._gate_info = None
        self._build()

    # --------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("摄像头:"))
        self.cam_combo = QComboBox()
        for i in range(4):
            self.cam_combo.addItem(f"设备 {i}", i)
        self.cam_combo.setFixedWidth(110)
        bar.addWidget(self.cam_combo)

        self.btn_start = QPushButton("▶ 开始检测")
        self.btn_start.clicked.connect(self.start_capture)
        bar.addWidget(self.btn_start)

        self.btn_stop = QPushButton("■ 停止")
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.btn_stop)

        self.btn_upload = QPushButton("📁 图片检测")
        self.btn_upload.clicked.connect(self.upload_image)
        bar.addWidget(self.btn_upload)

        self.chk_bar = QPushButton("尺寸条: 开")
        self.chk_bar.setCheckable(True)
        self.chk_bar.setChecked(True)
        self.chk_bar.clicked.connect(
            lambda: self.chk_bar.setText(
                "尺寸条: " + ("开" if self.chk_bar.isChecked() else "关")))
        bar.addWidget(self.chk_bar)

        # ★ 镜像开关：像照镜子（默认开）；关掉则是「别人看你」的真实视角
        self.chk_mirror = QPushButton("镜像: 开")
        self.chk_mirror.setCheckable(True)
        self.chk_mirror.setChecked(C.UI.MIRROR_PREVIEW)
        self.chk_mirror.setToolTip(
            "开：像照镜子（抬手往右，画面也往右）\n关：真实视角（别人看你的方向）")
        self.chk_mirror.clicked.connect(self._toggle_mirror)
        bar.addWidget(self.chk_mirror)

        bar.addStretch()
        self.fps_label = QLabel("FPS --")
        f = QFont(); f.setBold(True); self.fps_label.setFont(f)
        bar.addWidget(self.fps_label)
        outer.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)

        self.video = QLabel("点击「开始检测」打开摄像头\n\n"
                            "操作提示：让脸部完整进入画面，保持 30~60 cm 距离")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(600, 400)
        self.video.setStyleSheet(
            "background:#111;color:#888;border:1px solid #333;font-size:13px;")
        split.addWidget(self.video)

        right = QWidget()
        rl = QVBoxLayout(right)

        gb1 = QGroupBox("实时指标（人脸 ROI，归一化 112×112）")
        l1 = QVBoxLayout(gb1)
        self.metrics_label = QLabel("—")
        self.metrics_label.setFont(QFont("Consolas", 10))
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        l1.addWidget(self.metrics_label)
        rl.addWidget(gb1)

        gb2 = QGroupBox("质量门控 G0~G5")
        l2 = QVBoxLayout(gb2)
        self.gate_label = QLabel("—")
        self.gate_label.setWordWrap(True)
        l2.addWidget(self.gate_label)
        rl.addWidget(gb2)

        gb3 = QGroupBox("检出率统计")
        l3 = QVBoxLayout(gb3)
        self.rate_label = QLabel("—")
        l3.addWidget(self.rate_label)
        rl.addWidget(gb3)

        rl.addStretch()
        split.addWidget(right)
        split.setSizes([760, 400])

        self.fps_timer = QTimer(self)
        self.fps_timer.setInterval(C.UI.FPS_INTERVAL_MS)
        self.fps_timer.timeout.connect(self._refresh)

    # --------------------------------------------------------
    def start_capture(self) -> None:
        if self.thread is not None or self.open_thread is not None:
            return
        index = self.cam_combo.currentData()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.sampler_total = self.sampler_valid = 0

        # 耗时任务 → 工作线程（界面不卡）
        self.overlay.show_message("正在打开摄像头")
        self.log(f"打开设备 {index} …")
        self.open_thread = OpenDeviceThread(index, fast=True)
        self.open_thread.done.connect(self._on_opened)
        self.open_thread.start()

    def _on_opened(self, cap, profile) -> None:
        self.open_thread = None
        if cap is None:
            self.overlay.stop()
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            QMessageBox.warning(
                self, "打开失败",
                "无法打开摄像头。\n\n"
                "排查：\n"
                " 1. 是否被微信 / 钉钉 / Zoom 占用\n"
                " 2. 换一个设备 index\n"
                " 3. 确认设备管理器中有摄像头")
            return
        self.cap = cap
        self.profile = profile
        self.log(f"✅ {profile.resolution}  {profile.backend}  "
                 f"{profile.open_elapsed:.2f}s")
        self.thread = CaptureThread(cap, self._process, target_fps=30,
                                    mirror=self.chk_mirror.isChecked())
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.failed.connect(self._on_failed)
        self.thread.start()
        self.fps_timer.start()

    def _toggle_mirror(self) -> None:
        """切换镜像。开摄像头时立即生效；未开时只记住设置。"""
        on = self.chk_mirror.isChecked()
        self.chk_mirror.setText("镜像: " + ("开" if on else "关"))
        if self.thread is not None:
            self.thread.set_mirror(on)

    # --------------------------------------------------------
    def _process(self, frame):
        H, W = frame.shape[:2]
        pw = C.UI.PREVIEW_WIDTH
        if W > pw:
            s = pw / W
            work = cv2.resize(frame, (pw, int(H * s)), interpolation=cv2.INTER_AREA)
        else:
            work = frame

        faces = self.detector.detect(work)
        n = 0 if faces is None else len(faces)
        good_flags, labels = [], []
        best_m = None
        best_w = 0.0

        for row in (faces if faces is not None else []):
            fw = float(row[2])
            roi = self.detector.crop(work, row)
            lm = self.detector.landmarks_of(row)
            sc = self.detector.score_of(row)
            g = evaluate(roi, lm, fw, sc)
            good_flags.append(g.ok)
            labels.append("合格" if g.ok else f"!{g.reason}")
            if fw > best_w:
                best_w = fw
                best_m = metrics.compute(roi, lm, fw, sc)
                self._last_gate = g

        canvas = self.detector.draw(work, faces, good_flags=good_flags, labels=labels)
        if self.chk_bar.isChecked():
            canvas = self.detector.draw_face_size_bar(canvas, best_w)

        self._gate_info = None
        if n == 1 and best_m is not None and faces is not None:
            g = evaluate(self.detector.crop(work, faces[0]),
                         self.detector.landmarks_of(faces[0]),
                         float(faces[0][2]), self.detector.score_of(faces[0]))
            self._gate_info = (g.ok, g.message)

        self.sampler_total += 1
        if n > 0:
            self.sampler_valid += 1
        return canvas, {"faces": n, "metrics": best_m.to_dict() if best_m else None}

    def _on_frame(self, frame, info) -> None:
        if self.overlay.isVisible():
            self.overlay.stop()
        pm = bgr_to_qpixmap(frame, 0)
        if pm is not None:
            self.video.setPixmap(pm.scaled(
                self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        self._last_info = info

    def _on_failed(self, msg: str) -> None:
        self.log("❌ " + msg)
        self.stop_capture()

    # --------------------------------------------------------
    def _refresh(self) -> None:
        info = self._last_info
        self.fps_label.setText(f"FPS {info.get('fps', 0.0):5.1f}")

        n_faces = info.get("faces", 0)
        m = info.get("metrics")

        # ★ 指标面板必须与当前帧一致：
        #   没人脸时不能继续挂着上一帧的数字（那是「幽灵数据」，
        #   会让用户误以为「当前这帧的指标就是这样」）。
        if m:
            self.metrics_label.setText(
                f"清晰度   : {m['sharpness']:8.1f}\n"
                f"亮度     : {m['brightness']:8.1f}\n"
                f"对比度   : {m['contrast']:8.1f}\n"
                f"色温 R/B : {m['color_temp']:8.2f}\n"
                f"脸宽     : {m['face_width']:8.0f} px\n"
                f"眼睛倾角 : {m['eye_tilt']:8.1f} °\n"
                f"鼻偏比例 : {m['nose_offset']:8.2f}\n"
                f"置信度   : {m['score']:8.2f}")
        else:
            # 当前帧没有可用指标 → 清空，不留上一帧的残影
            self.metrics_label.setText(self._EMPTY_METRICS)

        # 门控标签：以「当前帧有几张脸」为准，不用可能过期的 _gate_info
        if n_faces == 0:
            self.gate_label.setText("未检测到人脸")
            self.gate_label.setStyleSheet("color:#888;")
        elif n_faces >= 2:
            self.gate_label.setText(f"⚠️ 画面中有 {n_faces} 张脸 · 无法逐帧判定")
            self.gate_label.setStyleSheet("color:#c60;font-weight:bold;")
        else:
            gi = getattr(self, "_gate_info", None)
            if gi:
                ok, msg = gi
                self.gate_label.setText(msg)
                self.gate_label.setStyleSheet(
                    "color:#0a0;font-weight:bold;" if ok
                    else "color:#c00;font-weight:bold;")
            else:
                self.gate_label.setText("—")
                self.gate_label.setStyleSheet("color:#888;")

        if self.sampler_total:
            rate = self.sampler_valid / self.sampler_total
            self.rate_label.setText(
                f"检出率 : {rate:.1%}   "
                f"{'✅ ≥90%' if rate >= C.Quality.DETECT_RATE_MIN else '⚠️ 低于 90%'}\n"
                f"有效帧 : {self.sampler_valid} / {self.sampler_total}\n"
                f"当前人脸数 : {n_faces}")

    # --------------------------------------------------------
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
        # ★ 停止后清空面板，避免残留上一帧的数字
        self._last_info = {}
        self._gate_info = None
        self.metrics_label.setText(self._EMPTY_METRICS)
        self.gate_label.setText("—")
        self.gate_label.setStyleSheet("color:#888;")

    def upload_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not path:
            return
        img = load_image(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", path)
            return
        faces = self.detector.detect(img)
        n = 0 if faces is None else len(faces)
        good_flags, labels = [], []
        for row in (faces if faces is not None else []):
            g = evaluate(self.detector.crop(img, row),
                         self.detector.landmarks_of(row),
                         float(row[2]), self.detector.score_of(row))
            good_flags.append(g.ok)
            labels.append("合格" if g.ok else f"!{g.reason}")
        canvas = self.detector.draw(img, faces, good_flags=good_flags, labels=labels)
        draw_hud(canvas, 0.0, n, "图片检测")
        pw = bgr_to_qpixmap(canvas, C.UI.PREVIEW_WIDTH)
        if pw is not None:
            self.video.setPixmap(pw)
        self.log(f"📁 {Path(path).name}: 检出 {n} 张脸")

        if n == 1:
            row = faces[0]
            m = metrics.compute(self.detector.crop(img, row),
                                self.detector.landmarks_of(row),
                                float(row[2]), self.detector.score_of(row))
            g = evaluate(self.detector.crop(img, row),
                         self.detector.landmarks_of(row),
                         float(row[2]), self.detector.score_of(row))
            self.metrics_label.setText(m.summary())
            self.gate_label.setText(g.message)
            self.gate_label.setStyleSheet(
                "color:#0a0;font-weight:bold;" if g.ok
                else "color:#c00;font-weight:bold;")


# ============================================================
# 占位页
# ============================================================
class PlaceholderPage(QWidget):
    def __init__(self, title: str, detail: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lab = QLabel(f"<h2>{title}</h2><p style='color:#888'>{detail}</p>")
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lab)


# ============================================================
# 主窗口
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(C.UI.WINDOW_TITLE)
        self.resize(*C.UI.WINDOW_SIZE)

        detector = None
        recognizer = None
        try:
            detector = FaceDetector()
        except Exception as exc:
            print(f"检测模型加载失败: {exc}")
        try:
            recognizer = FaceRecognizer()
        except Exception as exc:
            print(f"识别模型加载失败: {exc}")

        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)

        if detector is None:
            lay.addWidget(QLabel(
                "❌ YuNet 模型加载失败。\n"
                "请先运行：python tools/download_models.py"))
            self.tabs = None
        else:
            self.tabs = QTabWidget()
            self.detect_page = DetectPage(detector, LoadingOverlay(central),
                                          self._log)
            self.tabs.addTab(self.detect_page, "① 检测")

            if recognizer is None:
                self.enroll_page = PlaceholderPage(
                    "② 人脸录入",
                    "SFace 模型加载失败，录入功能不可用。\n"
                    "请先运行：python tools/download_models.py")
            else:
                self.enroll_page = EnrollPage(detector, recognizer,
                                              LoadingOverlay(central), self._log)
            self.tabs.addTab(self.enroll_page, "② 录入")

            if recognizer is None:
                self.recognize_page = PlaceholderPage(
                    "③ 人脸识别",
                    "SFace 模型加载失败，识别功能不可用。\n"
                    "请先运行：python tools/download_models.py")
            else:
                self.recognize_page = RecognizePage(detector, recognizer,
                                                    LoadingOverlay(central), self._log)
            self.tabs.addTab(self.recognize_page, "③ 识别")
            lay.addWidget(self.tabs)

        self.status = self.statusBar()
        self.status.showMessage(
            f"模型: {C.YUNET_MODEL.name}  |  数据库: {C.DB_PATH.name}")

    def _log(self, text: str) -> None:
        self.status.showMessage(text)
        print(text)

    def closeEvent(self, event):  # noqa: D102
        if getattr(self, "tabs", None) is not None:
            self.detect_page.stop_capture()
            if hasattr(self.enroll_page, "close_service"):
                self.enroll_page.close_service()
            if hasattr(self.recognize_page, "close_service"):
                self.recognize_page.close_service()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    # 直接最大化：录入页是「名单 + 四卡片」的主从布局，窗口越大越好用；
    # 用户仍可点右上角还原成窗口（还原后是 C.UI.WINDOW_SIZE）。
    win.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
