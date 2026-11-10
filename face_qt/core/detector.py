"""YuNet 人脸检测封装 —— 找出脸 + 5 个关键点。

设计依据：人脸识别系统_设计方案.md 第四章

接口约定（防止外部忘记）：
  · setInputSize 在 detect() 内部强制调用 —— 不给外部忘记的机会
  · detect() 返回统一为 (N,15) ndarray 或 None，绝不返回「奇怪的东西」
  · 通道顺序在入口统一（OpenCV 用 BGR）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core import config as C

# 让 core/ 下的模块也能 import 到 face_qt/ 根目录的模块（cn_text / model_path）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model_path import ascii_mirror  # noqa: E402


class FaceDetector:
    """YuNet 检测器。

    >>> det = FaceDetector()
    >>> faces = det.detect(frame)          # (N,15) 或 None
    >>> canvas = det.draw(frame, faces)
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or C.YUNET_MODEL)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YuNet 模型不存在: {self.model_path}")

        # ★ OpenCV 的 ONNX 加载器不支持中文路径 —— 自动镜像到 ASCII 路径
        self._load_path = ascii_mirror(self.model_path)

        self._net = cv2.FaceDetectorYN.create(
            model=self._load_path,
            config="",
            input_size=(320, 320),                 # 占位，每帧会被 setInputSize 覆盖
            score_threshold=C.Detect.SCORE_THRESHOLD,
            nms_threshold=C.Detect.NMS_THRESHOLD,
            top_k=C.Detect.TOP_K,
        )
        self._last_input_size: tuple[int, int] = (0, 0)

    # --------------------------------------------------------
    # 检测
    # --------------------------------------------------------
    def detect(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """检测人脸。

        Args:
            image_bgr: BGR 三通道图

        Returns:
            (N, 15) float32 —— 每行 [x,y,w,h, 右眼xy, 左眼xy, 鼻尖xy, 右嘴角xy, 左嘴角xy, score]
            None —— 无人脸 / 输入非法
        """
        if image_bgr is None or image_bgr.size == 0:
            return None
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        elif image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            return None

        h, w = image_bgr.shape[:2]
        # ★ 每帧必调，且必须与当前图像实际尺寸一致（否则框错位）
        self._net.setInputSize((w, h))
        self._last_input_size = (w, h)

        # ★ 无人脸时返回 None，不是空数组
        _retval, faces = self._net.detect(image_bgr)
        if faces is None:
            return None
        if faces.size == 0:
            return None
        return faces.astype(np.float32)

    # --------------------------------------------------------
    # 关键点提取
    # --------------------------------------------------------
    @staticmethod
    def landmarks_of(face_row: np.ndarray) -> np.ndarray:
        """从一行 (15,) 中取出 5 个关键点 → (5, 2)。

        列 4~13 每 2 列一个点。
        """
        pts = face_row[4:14].reshape(5, 2)
        return pts.astype(np.float32)

    @staticmethod
    def bbox_of(face_row: np.ndarray) -> tuple[int, int, int, int]:
        """从一行 (15,) 中取出 bbox (x, y, w, h) 整数。"""
        x, y, w, h = face_row[0:4]
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    @staticmethod
    def score_of(face_row: np.ndarray) -> float:
        return float(face_row[14])

    @staticmethod
    def crop(image_bgr: np.ndarray, face_row: np.ndarray,
             pad: float = 0.0) -> Optional[np.ndarray]:
        """按 bbox 裁出人脸 ROI（带可选外扩比例），自动裁剪到图像边界。"""
        x, y, w, h = FaceDetector.bbox_of(face_row)
        if w <= 0 or h <= 0:
            return None
        px = int(w * pad)
        py = int(h * pad)
        H, W = image_bgr.shape[:2]
        x0 = max(0, x - px)
        y0 = max(0, y - py)
        x1 = min(W, x + w + px)
        y1 = min(H, y + h + py)
        if x1 <= x0 or y1 <= y0:
            return None
        return image_bgr[y0:y1, x0:x1].copy()

    # --------------------------------------------------------
    # 绘制
    # --------------------------------------------------------
    def draw(self, image_bgr: np.ndarray, faces: Optional[np.ndarray],
             *,
             good_flags: Optional[list[bool]] = None,
             labels: Optional[list[str]] = None,
             colors: Optional[list] = None,
             show_points: bool = True) -> np.ndarray:
        """在图上画框 + 5 关键点 + 置信度。

        ★ 注意：cv2.rectangle / putText 是原地修改并返回 None，
          绝不能写成 canvas = cv2.putText(...) —— 那会把画布清空。

        Args:
            good_flags: 每张脸质量是否达标（决定框的颜色）
            labels:     每张脸的自定义标签（覆盖默认置信度文字）
            colors:     每张脸的**显式颜色**（BGR），优先于 good_flags；
                        某项为 None 则该项退回 good_flags 规则。
                        用途：识别页要把「非识别对象」画成中性灰，
                        而不是借用「质量不达标」的橙色。
        """
        canvas = image_bgr.copy()
        if faces is None or len(faces) == 0:
            _text(canvas, "未检测到人脸", (20, 40), scale=0.9)
            return canvas

        for i, row in enumerate(faces):
            x, y, w, h = self.bbox_of(row)
            good = True if good_flags is None or i >= len(good_flags) else good_flags[i]
            color = C.Detect.COLOR_BOX if good else C.Detect.COLOR_BOX_LOW
            if colors is not None and i < len(colors) and colors[i] is not None:
                color = colors[i]

            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

            if show_points:
                pts = self.landmarks_of(row)
                for j, (px, py) in enumerate(pts):
                    pc = C.Detect.KEYPOINT_COLORS[j % len(C.Detect.KEYPOINT_COLORS)]
                    cv2.circle(canvas, (int(px), int(py)),
                               C.Detect.KEYPOINT_RADIUS, pc, 2)

            # 标签
            if labels is not None and i < len(labels):
                text = labels[i]
            else:
                text = f"{self.score_of(row):.2f}"
            _text(canvas, text, (x, max(18, y - 8)), color=color, scale=0.6)

        return canvas

    def draw_face_size_bar(self, image_bgr: np.ndarray,
                           face_w: float) -> np.ndarray:
        """在画面底部画人脸尺寸条 —— 实时告诉用户「该靠近还是后退」。

        参照值：
            < FACE_WIDTH_MIN(80)   红区：太远
            ≥ FACE_WIDTH_TARGET(150) 绿区：合适
        """
        canvas = image_bgr
        H, W = canvas.shape[:2]
        bar_h = 76
        y0 = H - bar_h
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, y0), (W, H), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

        left, right = 160, W - 40
        cx = int(np.clip(
            left + (right - left) * (face_w / max(C.Quality.FACE_WIDTH_TARGET * 2, 1)),
            left, right,
        ))
        track_y = y0 + 34
        cv2.line(canvas, (left, track_y), (right, track_y), (110, 110, 110), 6)

        # 合格线
        ok_x = int(left + (right - left) *
                   (C.Quality.FACE_WIDTH_MIN / max(C.Quality.FACE_WIDTH_TARGET * 2, 1)))
        cv2.line(canvas, (ok_x, track_y - 12), (ok_x, track_y + 12), (0, 220, 0), 3)
        tgt_x = int(left + (right - left) *
                    (C.Quality.FACE_WIDTH_TARGET / max(C.Quality.FACE_WIDTH_TARGET * 2, 1)))
        cv2.line(canvas, (tgt_x, track_y - 16), (tgt_x, track_y + 16), (0, 255, 255), 3)

        color = (0, 220, 0) if face_w >= C.Quality.FACE_WIDTH_MIN else (0, 165, 255)
        cv2.circle(canvas, (cx, track_y), 10, color, -1)

        if face_w <= 0:
            hint = "未检测到人脸"
        elif face_w < C.Quality.FACE_WIDTH_MIN:
            hint = f"脸太小({face_w:.0f}px) 请靠近摄像头"
        elif face_w < C.Quality.FACE_WIDTH_TARGET:
            hint = f"脸宽 {face_w:.0f}px  可以，再近一点更稳"
        else:
            hint = f"脸宽 {face_w:.0f}px  距离合适"
        _text(canvas, hint, (left, y0 + 20), scale=0.62, color=color)
        return canvas

    # --------------------------------------------------------
    # 时序一致性（M2 验收用）
    # --------------------------------------------------------
    def detect_repeat(self, image_bgr: np.ndarray, times: int = 3
                      ) -> list[Optional[np.ndarray]]:
        """重复检测同一张图，用于验证确定性。"""
        return [self.detect(image_bgr) for _ in range(times)]


# ============================================================
# 绘制辅助
# ============================================================
def _text(canvas: np.ndarray, text: str, org: tuple[int, int],
          scale: float = 0.6, color: tuple = (255, 255, 255),
          thickness: int = 2) -> None:
    """写文字 —— 含中文则走 PIL 渲染（OpenCV putText 不支持中文，会显示方块）。

    原地修改，返回 None（与 cv2.putText 一致，防止误写成赋值）。
    """
    # 含非 ASCII → 用 PIL
    try:
        text.encode("ascii")
        ascii_only = True
    except UnicodeEncodeError:
        ascii_only = False

    if not ascii_only:
        try:
            from cn_text import put_chinese_text
            size = max(14, int(scale * 34))
            # PIL 的坐标是「文字左上角」；org 是 cv2 的「基线左下角」，
            # 所以往上移一个字高，让它落在框的上方
            put_chinese_text(canvas, text, (max(0, org[0]), max(0, org[1] - size)),
                             size=size, color=color)
            return
        except Exception:
            pass  # 退回英文占位

    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        cv2.putText(canvas, text, (org[0] + dx, org[1] + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 1,
                    cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def draw_hud(canvas: np.ndarray, fps: float, n_faces: int,
             extra: str = "") -> None:
    """左上角 HUD：FPS + 人脸数 + 附加信息。"""
    _text(canvas, f"FPS {fps:5.1f}", (16, 32), scale=0.7)
    _text(canvas, f"人脸 {n_faces}", (16, 62), scale=0.7)
    if extra:
        _text(canvas, extra, (16, 92), scale=0.6, color=(0, 255, 255))
