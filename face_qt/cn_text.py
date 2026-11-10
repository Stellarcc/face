"""在 OpenCV 图上绘制中文 —— OpenCV 的 putText 不支持中文（会显示方块）。

方案：用 PIL 渲染中文，再转回 ndarray。
     PIL 的字体从系统字体里挑（优先微软雅黑）。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\msyhbd.ttc",    # 微软雅黑 Bold
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",    # 宋体
]


@lru_cache(maxsize=8)
def _load_font(size: int):
    if not _HAS_PIL:
        return None
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return None


def put_chinese_text(bgr: np.ndarray, text: str, org: tuple[int, int],
                     size: int = 20,
                     color: tuple[int, int, int] = (255, 255, 255),
                     bg_color: tuple[int, int, int] | None = (0, 0, 0),
                     bg_alpha: float = 0.55) -> np.ndarray:
    """在 BGR 图上写中文（原地返回同尺寸数组）。

    Args:
        org: 文字左上角 (x, y)
        color: BGR 颜色
        bg_color: 背景条颜色，None 表示不画背景

    ★ 性能（2026-10-15 优化）：
        原实现把**整张图** BGR→RGB→PIL→再转回来，960×540 约 3~6 ms/次。
        而 HUD 每帧要画 3~5 处中文 → 单帧 15~25 ms，是卡顿的主因之一。
        现在改为**只转换文字所在的 ROI**（几十×几十像素），单次降到 ~0.3 ms。
    """
    font = _load_font(size)
    if font is None:
        # 没有 PIL 或字体 → 退回英文占位（不崩）
        cv2.putText(bgr, text.encode("ascii", "replace").decode(),
                    org, cv2.FONT_HERSHEY_SIMPLEX, size / 30.0,
                    color, 1, cv2.LINE_AA)
        return bgr

    x, y = int(org[0]), int(org[1])
    H, W = bgr.shape[:2]

    # ── 1. 先用 font.getbbox 估算文字尺寸（不需要建 Image）──
    try:
        bl, bt, br, bb = font.getbbox(text)
    except Exception:
        bl, bt, br, bb = 0, 0, len(text) * size, size
    tw, th = max(1, br - bl), max(1, bb - bt)

    pad = 4
    # 文字（含背景条 pad）在整图中的范围
    x0 = max(0, x + bl - pad)
    y0 = max(0, y + bt - pad)
    x1 = min(W, x + br + pad)
    y1 = min(H, y + bb + pad)
    if x1 <= x0 or y1 <= y0:
        return bgr                      # 完全在画面外

    # ── 2. 只对 ROI 做 PIL 往返 ──
    roi = bgr[y0:y1, x0:x1]
    img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img, "RGBA")

    ox, oy = x - x0, y - y0             # 文字锚点在 ROI 内的坐标
    bbox = draw.textbbox((ox, oy), text, font=font)
    if bg_color is not None:
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(bg_color[2], bg_color[1], bg_color[0],
                  int(255 * bg_alpha)))

    r, g, b = color[2], color[1], color[0]
    draw.text((ox, oy), text, font=font, fill=(r, g, b, 255))

    out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    roi[:] = out
    return bgr


def has_pil() -> bool:
    return _HAS_PIL
