"""图像格式转换 —— numpy BGR ↔ QImage。

PyQt6 的坑（不处理会花屏）：
    numpy 被 GC 后 QImage 变野指针 → 必须 .copy()，且保证内存连续
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PyQt6.QtGui import QImage, QPixmap


def bgr_to_qimage(bgr: np.ndarray) -> Optional[QImage]:
    """BGR ndarray → QImage（内存直拷，比编码+传输快一个数量级）。"""
    if bgr is None or bgr.size == 0:
        return None
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return None

    h, w = bgr.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    # ★ copy() 必不可少：否则 numpy 释放后 QImage 指向野指针 → 花屏
    return QImage(rgb.data, w, h, 3 * w,
                  QImage.Format.Format_RGB888).copy()


def bgr_to_qpixmap(bgr: np.ndarray, target_width: int = 0) -> Optional[QPixmap]:
    """BGR → QPixmap，可指定降采样宽度（显示够用即可，省 CPU）。"""
    if bgr is None or bgr.size == 0:
        return None
    if target_width and bgr.shape[1] > target_width:
        scale = target_width / bgr.shape[1]
        bgr = cv2.resize(bgr, (target_width, int(bgr.shape[0] * scale)),
                         interpolation=cv2.INTER_AREA)
    img = bgr_to_qimage(bgr)
    return QPixmap.fromImage(img) if img is not None else None


def qimage_to_bgr(img: QImage) -> Optional[np.ndarray]:
    """QImage → BGR ndarray（用于本地图片上传检测）。"""
    if img is None or img.isNull():
        return None
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(bytes(ptr), dtype=np.uint8).reshape(h, img.bytesPerLine())
    arr = arr[:, : w * 3].reshape(h, w, 3)
    return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def load_image(path: str) -> Optional[np.ndarray]:
    """读本地图片（支持中文路径）。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None
