"""质量指标计算 —— 清晰度 / 亮度 / 对比度 / 色温。

设计依据：人脸识别系统_设计方案.md 3.3 节

核心要点（全部是踩过坑的）：
  1. 清晰度必须先把 ROI 归一化到 112×112 再算 —— 拉普拉斯方差随尺寸变化
  2. 亮度与清晰度必须分开测 —— 低光会让清晰度必然趋近 0，但病因是没光
  3. 检查顺序必须是「亮度 → 清晰度」—— 亮度是更上游的原因
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import cv2
import numpy as np

from core import config as C


# ============================================================
# 单项指标
# ============================================================
def sharpness(roi_bgr: np.ndarray) -> float:
    """拉普拉斯方差，ROI 已归一化到 112×112。

    为什么必须归一化：相同五官边缘拉伸到更多像素后梯度变缓，
    方差显著下降（实测 80px 脸 2523 → 294px 脸 630，波动 5.4 倍）。
    归一化后波动降到 1.28 倍，一个阈值才能对大脸小脸都公平。
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    if roi_bgr.ndim == 2:
        gray = roi_bgr
    else:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (C.Quality.NORM_SIZE, C.Quality.NORM_SIZE),
                      interpolation=cv2.INTER_AREA)
    k = C.Quality.BLUR_KERNEL
    if k >= 3:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(roi_bgr: np.ndarray) -> float:
    """灰度均值。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    gray = roi_bgr if roi_bgr.ndim == 2 else cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def contrast(roi_bgr: np.ndarray) -> float:
    """灰度标准差。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    gray = roi_bgr if roi_bgr.ndim == 2 else cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def color_temperature(roi_bgr: np.ndarray) -> float:
    """R/B 通道比，1.0 附近为中性；>1.2 偏暖。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 1.0
    b = float(roi_bgr[:, :, 0].mean())
    r = float(roi_bgr[:, :, 2].mean())
    if b <= 1e-6:
        return 1.0
    return r / b


# ============================================================
# 姿态（用 5 个关键点）
# ============================================================
def eye_tilt_deg(landmarks: np.ndarray) -> float:
    """左右眼连线与水平线的夹角（绝对值，度）。

    landmarks: 4 个点，顺序 [右眼, 左眼, 鼻尖, 右嘴角, 左嘴角] 各 (x, y)
    """
    right_eye, left_eye = landmarks[0], landmarks[1]
    dx = float(left_eye[0] - right_eye[0])
    dy = float(left_eye[1] - right_eye[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return float(abs(np.degrees(np.arctan2(dy, dx))))


def nose_offset_ratio(landmarks: np.ndarray, face_w: float) -> float:
    """鼻尖相对双眼中点的横向偏移 / 脸宽。"""
    if face_w <= 1e-6:
        return 0.0
    eye_mid_x = (float(landmarks[0][0]) + float(landmarks[1][0])) / 2.0
    nose_x = float(landmarks[2][0])
    return float(abs(nose_x - eye_mid_x) / face_w)


# ============================================================
# 汇总
# ============================================================
@dataclass
class Metrics:
    """一帧的质量指标。"""

    sharpness: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    color_temp: float = 1.0
    face_width: float = 0.0
    eye_tilt: float = 0.0
    nose_offset: float = 0.0
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"清晰度 {self.sharpness:6.1f}  亮度 {self.brightness:5.1f}  "
            f"脸宽 {self.face_width:5.0f}px  置信度 {self.score:.2f}"
        )


def compute(roi_bgr: np.ndarray, landmarks: Optional[np.ndarray] = None,
            face_w: float = 0.0, score: float = 0.0) -> Metrics:
    """从人脸 ROI 计算全套指标。

    Args:
        roi_bgr:   人脸区域（未归一化，函数内部处理）
        landmarks: 5×2 关键点（全图坐标）
        face_w:    人脸框宽度（全图坐标，用于姿态）
        score:     检测置信度
    """
    m = Metrics(
        sharpness=sharpness(roi_bgr),
        brightness=brightness(roi_bgr),
        contrast=contrast(roi_bgr),
        color_temp=color_temperature(roi_bgr),
        face_width=float(face_w),
        score=float(score),
    )
    if landmarks is not None and len(landmarks) >= 3:
        m.eye_tilt = eye_tilt_deg(landmarks)
        m.nose_offset = nose_offset_ratio(landmarks, face_w)
    return m


def blur(roi_bgr: np.ndarray, ksize: int) -> np.ndarray:
    """测试用：人工制造模糊。"""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(roi_bgr, (k, k), 0)


# ============================================================
# 分位数统计（M1 报告用）
# ============================================================
def percentiles(values: list[float]) -> dict[str, float]:
    """返回 P10 / 中位 / P90；空列表返回全 0。"""
    if not values:
        return {"p10": 0.0, "median": 0.0, "p90": 0.0, "mean": 0.0, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(arr.mean()),
        "n": int(arr.size),
    }


def grade(value: float, thresholds: tuple[float, float, float]) -> str:
    """按 良好/可用/差 三档评级（thresholds 从高到低）。"""
    good, usable, _bad = thresholds
    if value >= good:
        return "良好"
    if value >= usable:
        return "可用"
    return "差"
