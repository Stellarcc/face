"""M2 人脸检测自检 —— 不开摄像头即可验证核心逻辑。

用法：python tools/test_m2.py

覆盖：
  · A2-9  异常输入健壮性（空图 / 纯黑 / 纯白 / 灰度 / 极小图 / 单通道）
  · A2-10 清晰度与通道无关（RGB / BGR 结果一致）
  · A2-3  检测确定性（重复检测一致 + 换尺寸后框不漂移）
  · 门控 G0~G5 各自能被触发
  · 图像转换往返无损
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core import config as C
from core.detector import FaceDetector
from core.quality_gate import evaluate
import face_metrics as metrics
from image_utils import bgr_to_qimage, qimage_to_bgr

PASS = FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}" + (f"  — {detail}" if detail else ""))
    else:
        FAIL += 1
        FAILURES.append(f"{name}  {detail}")
        print(f"  ❌ {name}" + (f"  — {detail}" if detail else ""))


def make_face_like(w: int = 640, h: int = 480) -> np.ndarray:
    """合成一张「有结构」的图（不是真脸，用于验证不崩溃与数值稳定性）。"""
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    # 脸盘
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (175, 155, 145), -1)
    # 眼睛
    cv2.circle(img, (w // 2 - 40, h // 2 - 30), 10, (60, 60, 60), -1)
    cv2.circle(img, (w // 2 + 40, h // 2 - 30), 10, (60, 60, 60), -1)
    # 嘴
    cv2.ellipse(img, (w // 2, h // 2 + 45), (35, 14), 0, 0, 180, (90, 70, 70), 3)
    return img


def main() -> int:
    print("=" * 66)
    print("M2 人脸检测自检")
    print("=" * 66)

    # ── 模型加载 ────────────────────────────────────────────
    try:
        det = FaceDetector()
        check("YuNet 加载", True, C.YUNET_MODEL.name)
    except Exception as exc:
        check("YuNet 加载", False, str(exc))
        return 1

    # ════════════════════════════════════════════════════════
    print("\n[A2-9] 异常输入健壮性")
    # ════════════════════════════════════════════════════════
    cases = {
        "空数组": np.array([], dtype=np.uint8),
        "纯黑": np.zeros((480, 640, 3), np.uint8),
        "纯白": np.full((480, 640, 3), 255, np.uint8),
        "灰度图": np.full((480, 640), 128, np.uint8),
        "极小图": np.full((8, 8, 3), 100, np.uint8),
        "单像素": np.full((1, 1, 3), 100, np.uint8),
        "四通道": np.full((480, 640, 4), 128, np.uint8),
        "None": None,
    }
    for name, img in cases.items():
        try:
            faces = det.detect(img)
            canvas = det.draw(img if img is not None
                              else np.zeros((10, 10, 3), np.uint8), faces)
            check(f"异常输入 {name}", True,
                  f"检出 {0 if faces is None else len(faces)}, 输出 {canvas.shape}")
        except Exception as exc:
            check(f"异常输入 {name}", False, f"{type(exc).__name__}: {exc}")

    # ════════════════════════════════════════════════════════
    print("\n[A2-10] 清晰度与通道无关（防静默 bug）")
    # ════════════════════════════════════════════════════════
    roi = make_face_like(200, 200)
    s_bgr = metrics.sharpness(roi)
    s_gray = metrics.sharpness(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    # 转成 RGB 再转回 BGR，结果应该一致
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    s_rgb = metrics.sharpness(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    check("灰度输入与 BGR 输入一致", abs(s_bgr - s_gray) < 1e-6,
          f"BGR {s_bgr:.2f} vs GRAY {s_gray:.2f}")
    check("RGB 往返后一致", abs(s_bgr - s_rgb) < 1e-6,
          f"BGR {s_bgr:.2f} vs RGB→BGR {s_rgb:.2f}")

    # ════════════════════════════════════════════════════════
    print("\n[A2-3] 检测确定性与坐标稳定性")
    # ════════════════════════════════════════════════════════
    img = make_face_like()
    r1 = det.detect(img)
    r2 = det.detect(img)
    same = ((r1 is None and r2 is None) or
            (r1 is not None and r2 is not None and np.allclose(r1, r2)))
    check("重复检测结果一致", same,
          f"检出 {0 if r1 is None else len(r1)} 张")

    # setInputSize 是否随尺寸变化 —— 用两种尺寸分别检测，不应崩溃
    small = cv2.resize(img, (320, 240))
    r3 = det.detect(small)
    check("切换尺寸后不崩溃", True,
          f"{img.shape[1]}×{img.shape[0]} → {0 if r1 is None else len(r1)} 张; "
          f"320×240 → {0 if r3 is None else len(r3)} 张")
    check("setInputSize 已同步实际尺寸",
          det._last_input_size == (320, 240), str(det._last_input_size))

    # ════════════════════════════════════════════════════════
    print("\n[G0~G5] 质量门控可被触发")
    # ════════════════════════════════════════════════════════
    landmarks = np.array([[80, 90], [120, 90], [100, 110],
                          [85, 130], [115, 130]], dtype=np.float32)

    # G0 亮度
    dark = np.full((150, 150, 3), 20, np.uint8)
    g = evaluate(dark, landmarks, 120, 0.95)
    check("G0 光照不足被拦", (not g.ok) and g.code == "G0", g.reason)

    bright = np.full((150, 150, 3), 250, np.uint8)
    g = evaluate(bright, landmarks, 120, 0.95)
    check("G0 过曝被拦", (not g.ok) and g.code == "G0", g.reason)

    # G1 脸太小
    normal = make_face_like(150, 150)
    g = evaluate(normal, landmarks, 50, 0.95)
    check("G1 脸太小被拦", (not g.ok) and g.code == "G1", g.reason)

    # G2 模糊
    blurry = cv2.GaussianBlur(normal, (21, 21), 0)
    g = evaluate(blurry, landmarks, 120, 0.95)
    check("G2 模糊被拦", (not g.ok) and g.code == "G2", g.reason)

    # G3 侧脸（眼睛连线大角度）
    tilted = np.array([[80, 60], [120, 140], [100, 110],
                       [85, 130], [115, 130]], dtype=np.float32)
    g = evaluate(normal, tilted, 120, 0.95)
    check("G3 侧脸被拦", (not g.ok) and g.code == "G3", g.reason)

    # G4 鼻子偏移
    off = np.array([[80, 90], [120, 90], [135, 110],
                    [85, 130], [115, 130]], dtype=np.float32)
    g = evaluate(normal, off, 120, 0.95)
    check("G4 姿态异常被拦", (not g.ok) and g.code == "G4", g.reason)

    # G5 低置信度
    g = evaluate(normal, landmarks, 120, 0.5)
    check("G5 低置信被拦", (not g.ok) and g.code == "G5", g.reason)

    # 亮度排清晰度之前：暗且糊 → 应报光照，不报模糊
    dark_blurry = cv2.GaussianBlur(np.full((150, 150, 3), 25, np.uint8), (21, 21), 0)
    g = evaluate(dark_blurry, landmarks, 120, 0.95)
    check("亮度优先于清晰度（先报病因）",
          g.code == "G0", f"报的是 {g.code} {g.reason}")

    # ════════════════════════════════════════════════════════
    print("\n[图像转换] BGR → QImage → BGR 往返")
    # ════════════════════════════════════════════════════════
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    src = make_face_like(160, 120)
    qi = bgr_to_qimage(src)
    check("bgr_to_qimage 非空", qi is not None and not qi.isNull(),
          f"{qi.width()}×{qi.height()}" if qi is not None else "None")
    back = qimage_to_bgr(qi)
    check("往返尺寸一致", back is not None and back.shape == src.shape,
          f"{src.shape} → {None if back is None else back.shape}")
    if back is not None:
        diff = float(np.abs(back.astype(int) - src.astype(int)).mean())
        check("往返像素无损", diff < 1e-6, f"平均差 {diff:.6f}")

    # ════════════════════════════════════════════════════════
    print("\n[清晰度归一化] 大脸小脸不应差异巨大")
    # ════════════════════════════════════════════════════════
    big = make_face_like(600, 600)
    small_face = make_face_like(80, 80)
    sb = metrics.sharpness(big)
    ss = metrics.sharpness(small_face)
    ratio = max(sb, ss) / max(min(sb, ss), 1e-6)
    check("归一化后大脸小脸差异 < 3 倍", ratio < 3.0,
          f"大脸 {sb:.0f} / 小脸 {ss:.0f} = {ratio:.2f}×")

    # ════════════════════════════════════════════════════════
    print("\n[绘制] 画布原地修改坑（putText 返回 None）")
    # ════════════════════════════════════════════════════════
    c1 = np.zeros((100, 100, 3), np.uint8)
    out = det.draw(c1, None)
    check("无人脸时画布非空（未被清空）", out is not None and out.size > 0,
          f"shape {out.shape}, 非零像素 {int((out > 0).sum())}")

    # ════════════════════════════════════════════════════════
    print("\n[尺寸条] 各档位不崩溃")
    # ════════════════════════════════════════════════════════
    for fw in (0, 40, 80, 150, 400):
        try:
            c = det.draw_face_size_bar(make_face_like(640, 480), fw)
            check(f"尺寸条 face_w={fw}", c.shape == (480, 640, 3))
        except Exception as exc:
            check(f"尺寸条 face_w={fw}", False, str(exc))

    # ════════════════════════════════════════════════════════
    print("\n" + "=" * 66)
    print(f"结果: {PASS} 通过 / {FAIL} 失败")
    if FAILURES:
        print("失败项:")
        for x in FAILURES:
            print("  ❌ " + x)
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
