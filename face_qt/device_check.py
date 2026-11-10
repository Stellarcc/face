"""M1 设备体检 —— 独立入口（两个按钮：开始检测 / 关闭摄像头）。

用法：python device_check.py

设计依据：人脸识别系统_实施方案.md M1

为什么独立入口：M1 验收时不用启动整个 app，减少干扰因素。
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
    QVBoxLayout, QWidget,
)

import camera_device as cam
import face_metrics as metrics
import report as report_mod
from capture import CaptureThread, OpenDeviceThread
from core import config as C
from core.detector import FaceDetector, draw_hud
from image_utils import bgr_to_qpixmap
from loading import LoadingOverlay
from core.quality_gate import evaluate


class DeviceCheckWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("设备体检 · M1")
        self.resize(*C.UI.WINDOW_SIZE)

        self.cap = None
        self.profile = None
        self.detector: FaceDetector | None = None
        self.thread: CaptureThread | None = None
        self.open_thread: OpenDeviceThread | None = None
        self.sampler = report_mod.Sampler()
        self._frame_for_upload = None

        self._build_ui()
        self.overlay = LoadingOverlay(self.centralWidget())

        # 加载模型（纯本地，快）
        try:
            self.detector = FaceDetector()
            self._log(f"✅ YuNet 模型已加载: {C.YUNET_MODEL.name}")
        except Exception as exc:
            self._log(f"❌ 模型加载失败: {exc}")

    # --------------------------------------------------------
    # UI
    # --------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        # ── 顶部控制条 ──────────────────────────────────────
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

        self.btn_stop = QPushButton("■ 关闭摄像头")
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.btn_stop)

        self.btn_upload = QPushButton("📁 上传图片检测")
        self.btn_upload.clicked.connect(self.upload_image)
        bar.addWidget(self.btn_upload)

        self.btn_save = QPushButton("💾 导出报告")
        self.btn_save.clicked.connect(self.export_report)
        self.btn_save.setEnabled(False)
        bar.addWidget(self.btn_save)

        bar.addStretch()
        self.fps_label = QLabel("FPS --")
        f = QFont(); f.setBold(True); self.fps_label.setFont(f)
        bar.addWidget(self.fps_label)
        outer.addLayout(bar)

        # ── 主体 ────────────────────────────────────────────
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)

        self.video = QLabel("点击「开始检测」打开摄像头")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 400)
        self.video.setStyleSheet(
            "background:#111; color:#888; border:1px solid #333; font-size:14px;")
        split.addWidget(self.video)

        right = QWidget()
        rl = QVBoxLayout(right)

        gb1 = QGroupBox("实时指标")
        l1 = QVBoxLayout(gb1)
        self.metrics_label = QLabel("—")
        self.metrics_label.setFont(QFont("Consolas", 10))
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        l1.addWidget(self.metrics_label)
        rl.addWidget(gb1)

        gb2 = QGroupBox("质检结果")
        l2 = QVBoxLayout(gb2)
        self.gate_label = QLabel("—")
        self.gate_label.setWordWrap(True)
        l2.addWidget(self.gate_label)
        rl.addWidget(gb2)

        gb3 = QGroupBox("体检报告")
        l3 = QVBoxLayout(gb3)
        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setFont(QFont("Consolas", 9))
        l3.addWidget(self.report_view)
        rl.addWidget(gb3, 1)

        split.addWidget(right)
        split.setSizes([740, 420])

        # ── 状态栏 ──────────────────────────────────────────
        self.status = self.statusBar()
        self.status.showMessage("就绪")

        self.fps_timer = QTimer(self)
        self.fps_timer.setInterval(C.UI.FPS_INTERVAL_MS)
        self.fps_timer.timeout.connect(self._refresh_status)

    # --------------------------------------------------------
    # 开始检测
    # --------------------------------------------------------
    def start_capture(self) -> None:
        if self.thread is not None or self.open_thread is not None:
            return
        if self.detector is None:
            QMessageBox.critical(self, "错误", "YuNet 模型未加载，请先运行 tools/download_models.py")
            return

        index = self.cam_combo.currentData()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.sampler = report_mod.Sampler()
        self.report_view.clear()

        # ★ 耗时任务放工作线程 —— 绝不在 UI 线程里 open
        self.overlay.show_message("正在打开摄像头")
        self._log(f"正在打开设备 {index}（日常模式 open_best，约 1 秒）…")
        self.open_thread = OpenDeviceThread(index, fast=True)
        self.open_thread.done.connect(self._on_opened)
        self.open_thread.start()
        # ← 立即返回，UI 线程空出来，界面不卡

    def _on_opened(self, cap, profile) -> None:
        self.open_thread = None
        if cap is None:
            self.overlay.stop()
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            msg = ("无法打开摄像头。\n\n"
                   "排查：\n"
                   "  1. 是否被微信 / 钉钉 / Zoom 占用？先关闭它们\n"
                   "  2. 换一个设备 index 再试\n"
                   "  3. 设备管理器中确认摄像头存在")
            self._log("❌ " + msg.replace("\n", " "))
            QMessageBox.warning(self, "打开失败", msg)
            return

        self.cap = cap
        self.profile = profile
        self._log("✅ 已打开：" + str(profile.resolution)
                  + f"  后端 {profile.backend}  {profile.open_elapsed:.2f}s")
        for a in profile.attempts:
            self._log("    " + str(a))

        self.thread = CaptureThread(cap, self._process_frame, target_fps=30)
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.failed.connect(self._on_failed)
        self.thread.start()
        self.fps_timer.start()

    # --------------------------------------------------------
    # 每帧处理（在采集线程里执行）
    # --------------------------------------------------------
    def _process_frame(self, frame):
        H, W = frame.shape[:2]
        # 在预览尺度检测（省 CPU），坐标与画布同尺度，无错位
        pw = C.UI.PREVIEW_WIDTH
        if W > pw:
            s = pw / W
            work = cv2.resize(frame, (pw, int(H * s)), interpolation=cv2.INTER_AREA)
        else:
            work = frame

        faces = self.detector.detect(work)
        n = 0 if faces is None else len(faces)

        info: dict = {"faces": n, "metrics": None, "gate": None}
        best_m = None
        best_w = 0.0
        if faces is not None and n > 0:
            # 取最大那张脸做指标
            row = max(faces, key=lambda r: r[2] * r[3])
            best_w = float(row[2])
            roi = self.detector.crop(work, row)
            lm = self.detector.landmarks_of(row)
            m = metrics.compute(roi, lm, best_w, self.detector.score_of(row))
            best_m = m
            g = evaluate(roi, lm, best_w, self.detector.score_of(row))
            info["metrics"] = m.to_dict()
            info["gate"] = (g.ok, g.message)
            good = [abs(r[2] - best_w) < 1e-3 or True for r in faces]
            canvas = self.detector.draw(work, faces, good_flags=good)
        else:
            canvas = self.detector.draw(work, faces)

        canvas = self.detector.draw_face_size_bar(canvas, best_w)
        # 累积采样
        self.sampler.add_frame(n, best_m)
        return canvas, info

    def _on_frame(self, frame, info) -> None:
        # 首帧到达才撤遮罩（不用固定延时）
        if self.overlay.isVisible():
            self.overlay.stop()
        pm = bgr_to_qpixmap(frame, target_width=0)   # 已在预览尺度处理过
        if pm is not None:
            self.video.setPixmap(pm.scaled(
                self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        self._last_info = info

    def _on_failed(self, msg: str) -> None:
        self._log("❌ " + msg)
        self.stop_capture()

    # --------------------------------------------------------
    # 状态栏刷新（低频）
    # --------------------------------------------------------
    def _refresh_status(self) -> None:
        info = getattr(self, "_last_info", None)
        if not info:
            return
        fps = info.get("fps", 0.0)
        self.fps_label.setText(f"FPS {fps:5.1f}")

        m = info.get("metrics")
        if m:
            self.metrics_label.setText(
                f"清晰度   : {m['sharpness']:8.1f}\n"
                f"亮度     : {m['brightness']:8.1f}\n"
                f"对比度   : {m['contrast']:8.1f}\n"
                f"色温 R/B : {m['color_temp']:8.2f}\n"
                f"脸宽     : {m['face_width']:8.0f} px\n"
                f"眼睛倾角 : {m['eye_tilt']:8.1f} °\n"
                f"鼻偏比例 : {m['nose_offset']:8.2f}\n"
                f"置信度   : {m['score']:8.2f}\n"
                f"──────────────\n"
                f"检出率   : {self.sampler.detect_rate:8.1%}\n"
                f"有效帧   : {self.sampler.valid_frames:8d} / {self.sampler.total_frames}"
            )
        gate = info.get("gate")
        if gate:
            ok, msg = gate
            self.gate_label.setText(msg)
            self.gate_label.setStyleSheet(
                "color:#0a0;font-weight:bold;" if ok else "color:#c00;font-weight:bold;")
        elif info.get("faces", 0) == 0:
            self.gate_label.setText("未检测到人脸")
            self.gate_label.setStyleSheet("color:#888;")

    # --------------------------------------------------------
    # 关闭摄像头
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

        # 生成报告
        if self.sampler.total_frames > 0 and self.profile is not None:
            fps = getattr(self, "_last_info", {}).get("fps", 0.0)
            self._last_report = report_mod.build_report(
                self.sampler, self.profile, fps, self.profile.fourcc)
            self.report_view.setPlainText(self._last_report)
            self.btn_save.setEnabled(True)
            self._log("📋 体检报告已生成，点「导出报告」保存到 output/")
        self.sampler = report_mod.Sampler()
        self.status.showMessage("已关闭")

    # --------------------------------------------------------
    # 上传图片检测
    # --------------------------------------------------------
    def upload_image(self) -> None:
        if self.detector is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if not path:
            return
        from image_utils import load_image
        img = load_image(path)
        if img is None:
            QMessageBox.warning(self, "读取失败", f"无法读取: {path}")
            return

        faces = self.detector.detect(img)
        n = 0 if faces is None else len(faces)
        good_flags, labels = [], []
        for row in faces if faces is not None else []:
            roi = self.detector.crop(img, row)
            lm = self.detector.landmarks_of(row)
            g = evaluate(roi, lm, float(row[2]), self.detector.score_of(row))
            good_flags.append(g.ok)
            labels.append("合格" if g.ok else f"!{g.reason}")
        canvas = self.detector.draw(img, faces, good_flags=good_flags, labels=labels)
        draw_hud(canvas, 0.0, n, "图片检测")
        pm = bgr_to_qpixmap(canvas, target_width=C.UI.PREVIEW_WIDTH)
        if pm is not None:
            self.video.setPixmap(pm)
        self._log(f"📁 {Path(path).name}: 检出 {n} 张脸")

        if n == 1:
            row = faces[0]
            roi = self.detector.crop(img, row)
            lm = self.detector.landmarks_of(row)
            m = metrics.compute(roi, lm, float(row[2]), self.detector.score_of(row))
            g = evaluate(roi, lm, float(row[2]), self.detector.score_of(row))
            self.metrics_label.setText(g.message + "\n\n" + m.summary())
            self.gate_label.setText(g.message)
            self.gate_label.setStyleSheet(
                "color:#0a0;font-weight:bold;" if g.ok else "color:#c00;font-weight:bold;")

    # --------------------------------------------------------
    def export_report(self) -> None:
        text = getattr(self, "_last_report", "")
        if not text:
            return
        path = report_mod.save_report(text)
        QMessageBox.information(self, "已导出", f"报告已保存到:\n{path}")
        self._log(f"💾 报告已导出: {path}")

    def _log(self, text: str) -> None:
        self.status.showMessage(text)
        print(text)

    def closeEvent(self, event):  # noqa: D102
        self.stop_capture()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = DeviceCheckWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
