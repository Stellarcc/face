"""采集线程 + 打开设备线程 —— 界面共用。

设计依据：人脸识别系统_实施方案.md M2「界面响应性」

核心原则：
    任何超过 200 ms 的操作，都不能放在 UI 线程。
    加载遮罩解决的是「让用户知道在等」，不解决「界面卡」—— 两者必须分开处理。
"""
from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core import config as C
import camera_device as cam


# ============================================================
# 打开设备线程（耗时 0.8~6 秒，绝不能放 UI 线程）
# ============================================================
class OpenDeviceThread(QThread):
    """在工作线程里打开摄像头。

    信号：
        done(cap, profile) —— 打开完成（cap 可能为 None）
    """

    done = pyqtSignal(object, object)

    def __init__(self, index: int = 0, fast: bool = True):
        super().__init__()
        self.index = index
        self.fast = fast

    def run(self) -> None:  # noqa: D102
        try:
            cap, profile = cam.open_best(self.index, fast=self.fast)
        except Exception:
            cap, profile = None, None
        self.done.emit(cap, profile)


# ============================================================
# 采集线程（采集与渲染解耦）
# ============================================================
class CaptureThread(QThread):
    """持续读帧 → 回调处理 → 发信号给 UI。

    信号：
        frame_ready(annotated_bgr, info_dict) —— 处理完成的一帧
        failed(str)                           —— 读帧失败
    """

    frame_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, cap: cv2.VideoCapture, processor=None,
                 target_fps: int = 30, mirror: bool = False):
        """
        Args:
            cap:       已打开的 VideoCapture
            processor: callable(frame_bgr) -> (annotated_bgr, info_dict)
                       在采集线程里执行（检测 + 画框都在这，UI 只负责贴图）
            target_fps: 限速，避免空转吃满 CPU
            mirror:    水平镜像（像照镜子）。★ 在检测之前翻转，
                       这样人脸框和 5 点与显示方向一致。
        """
        super().__init__()
        self._cap = cap
        self._processor = processor
        self._running = False
        self._target_fps = max(1, target_fps)
        self._mirror = mirror
        self._fail_streak = 0
        self._fps = 0.0

    def set_mirror(self, on: bool) -> None:
        """运行时切换镜像（下一帧生效）。"""
        self._mirror = bool(on)

    # --------------------------------------------------------
    def run(self) -> None:  # noqa: D102
        self._running = True
        interval = 1.0 / self._target_fps
        t_last = time.time()
        n = 0
        t_fps = time.time()

        while self._running:
            t0 = time.time()
            frame = cam.safe_read(self._cap)          # ★ 坏帧防护
            if frame is None:
                self._fail_streak += 1
                if self._fail_streak > 30:
                    self.failed.emit("连续读帧失败，摄像头可能已断开")
                    break
                self.msleep(20)
                continue
            self._fail_streak = 0

            # ★ 镜像（像照镜子）：必须在检测之前翻转，
            #   否则画框与 5 点会落在左右相反的位置。
            if self._mirror:
                frame = cv2.flip(frame, 1)              # 1 = 水平翻转

            try:
                if self._processor is not None:
                    annotated, info = self._processor(frame)
                else:
                    annotated, info = frame, {}
            except Exception as exc:                   # 处理异常不该杀线程
                annotated, info = frame, {"error": str(exc)}

            if annotated is not None:
                # FPS 统计
                n += 1
                if time.time() - t_fps >= 0.5:
                    self._fps = n / (time.time() - t_fps)
                    n = 0
                    t_fps = time.time()
                info = dict(info or {})
                info["fps"] = self._fps
                self.frame_ready.emit(annotated, info)

            # 限速
            sleep = interval - (time.time() - t0)
            if sleep > 0:
                self.msleep(int(sleep * 1000))
            _ = t_last

        try:
            self._cap.release()
        except Exception:
            pass

    # --------------------------------------------------------
    def stop(self) -> None:
        self._running = False
        self.wait(1500)


# ============================================================
# 处理管线（采集线程内调用，可复用于图片检测）
# ============================================================
class DetectionPipeline:
    """读帧 → 检测 → 算指标 → 画框；返回带标注的图像与信息。"""

    def __init__(self, detector, show_size_bar: bool = True,
                 show_metrics: bool = True, preview_width: int = 0):
        self.detector = detector
        self.show_size_bar = show_size_bar
        self.show_metrics = show_metrics
        self.preview_width = preview_width or C.UI.PREVIEW_WIDTH
        self.last_metrics = None

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        # 为了速度，检测在预览尺度上做（坐标同尺度，画框无偏移）
        H, W = frame.shape[:2]
        if W > self.preview_width:
            scale = self.preview_width / W
            work = cv2.resize(frame, (self.preview_width, int(H * scale)),
                              interpolation=cv2.INTER_AREA)
        else:
            work = frame

        faces = self.detector.detect(work)            # setInputSize 内部已强制
        n = 0 if faces is None else len(faces)

        info: dict = {"faces": n, "quality": None, "metrics": None}
        good_flags: list[bool] = []
        labels: list[str] = []
        best_w = 0.0

        if faces is not None and n > 0:
            from core import quality_gate
            for row in faces:
                fw = float(row[2])
                best_w = max(best_w, fw)
                roi = self.detector.crop(work, row)
                lm = self.detector.landmarks_of(row)
                met = quality_gate.evaluate_metrics(roi, lm, fw,
                                                    self.detector.score_of(row))
                good_flags.append(met["ok"])
                labels.append(met["short"])
            # 单脸时把完整指标带回 UI
            if n == 1:
                info["quality"] = good_flags[0]
                info["metrics"] = met["metrics"]

        canvas = self.detector.draw(work, faces, good_flags=good_flags,
                                    labels=labels)
        if self.show_size_bar:
            canvas = self.detector.draw_face_size_bar(canvas, best_w)

        return canvas, info


def make_detection_pipeline(detector, **kw) -> DetectionPipeline:
    return DetectionPipeline(detector, **kw)
