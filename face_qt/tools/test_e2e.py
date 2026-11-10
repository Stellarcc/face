"""端到端验证 —— 用真实（或高仿真）人脸走完整链路，并把标注图存盘肉眼确认。

用法：python tools/test_e2e.py [图片路径]

不给参数时，自动生成一张「仿真人脸」并检测（验证链路不崩），
同时提示：真实人脸请自行传入图片以完成 A0-7 / A2-2 的肉眼确认。

输出：output/e2e_annotated.jpg —— 带框和 5 点的结果图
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


def synth_face(w: int = 720, h: int = 720) -> np.ndarray:
    """画一张尽量像脸的图（含眉毛、眼睛、鼻子、嘴、眼镜）——
    仍然不是真脸，但结构更丰富，可用于验证链路。
    """
    img = np.full((h, w, 3), 205, np.uint8)
    # 脸盘（椭圆）
    cv2.ellipse(img, (w // 2, h // 2 + 10), (150, 190), 0, 0, 360,
                (168, 152, 142), -1)
    # 头发
    cv2.ellipse(img, (w // 2, h // 2 - 90), (160, 110), 0, 180, 360,
                (60, 55, 50), -1)
    # 眉毛
    cv2.ellipse(img, (w // 2 - 62, h // 2 - 55), (38, 10), 0, 180, 360,
                (55, 50, 48), 5)
    cv2.ellipse(img, (w // 2 + 62, h // 2 - 55), (38, 10), 0, 180, 360,
                (55, 50, 48), 5)
    # 眼睛（眼白 + 瞳孔 + 高光）
    for ex in (-62, 62):
        cv2.ellipse(img, (w // 2 + ex, h // 2 - 20), (30, 18), 0, 0, 360,
                    (245, 245, 245), -1)
        cv2.circle(img, (w // 2 + ex, h // 2 - 20), 12, (75, 55, 40), -1)
        cv2.circle(img, (w // 2 + ex, h // 2 - 20), 5, (25, 20, 18), -1)
        cv2.circle(img, (w // 2 + ex - 4, h // 2 - 25), 4, (255, 255, 255), -1)
    # 鼻梁 + 鼻头
    cv2.line(img, (w // 2, h // 2 - 15), (w // 2, h // 2 + 45),
             (150, 135, 125), 12)
    cv2.ellipse(img, (w // 2, h // 2 + 50), (24, 16), 0, 0, 360,
                (148, 132, 122), -1)
    cv2.circle(img, (w // 2 - 8, h // 2 + 52), 5, (110, 95, 88), -1)
    cv2.circle(img, (w // 2 + 8, h // 2 + 52), 5, (110, 95, 88), -1)
    # 嘴
    cv2.ellipse(img, (w // 2, h // 2 + 105), (60, 24), 0, 0, 180,
                (95, 70, 78), -1)
    cv2.ellipse(img, (w // 2, h // 2 + 100), (60, 12), 0, 180, 360,
                (120, 90, 95), -1)
    # 脸颊明暗（增加高频纹理）
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 6, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def annotate(img: np.ndarray, det: FaceDetector, tag: str) -> np.ndarray:
    faces = det.detect(img)
    n = 0 if faces is None else len(faces)
    print(f"\n[{tag}] 输入 {img.shape[1]}×{img.shape[0]}  检出 {n} 张脸")

    good_flags, labels = [], []
    for row in (faces if faces is not None else []):
        x, y, w, h = det.bbox_of(row)
        score = det.score_of(row)
        roi = det.crop(img, row)
        lm = det.landmarks_of(row)
        m = metrics.compute(roi, lm, float(w), score)
        g = evaluate(roi, lm, float(w), score)
        good_flags.append(g.ok)
        labels.append(f"{score:.2f} {'OK' if g.ok else g.reason}")
        print(f"  框 ({x},{y}) {w}×{h}  score={score:.3f}")
        print(f"    5 点: " + ", ".join(
            f"({int(p[0])},{int(p[1])})" for p in lm))
        print(f"    指标: {m.summary()}")
        print(f"    门控: {g.message}")

    canvas = det.draw(img, faces, good_flags=good_flags, labels=labels)
    canvas = det.draw_face_size_bar(
        canvas, max([float(r[2]) for r in faces], default=0.0))
    out = C.OUTPUT_DIR / f"e2e_{tag}.jpg"
    cv2.imencode(".jpg", canvas)[1].tofile(str(out))
    print(f"  已保存标注图: {out}")
    return canvas


def main() -> int:
    print("=" * 66)
    print("端到端验证（检测 → 5 点 → 指标 → 门控 → 绘制）")
    print("=" * 66)
    det = FaceDetector()

    if len(sys.argv) > 1:
        path = sys.argv[1]
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            print(f"❌ 无法读取: {path}")
            return 1
        annotate(img, det, "user")
    else:
        print("未提供图片，使用仿真人脸验证链路（不代表真实检测效果）")
        annotate(synth_face(), det, "synth")
        print("\n提示：如需完成 A0-7 / A2-2 的肉眼确认，请传入一张真实照片：")
        print("  python tools/test_e2e.py 你的照片.jpg")

    print("\n" + "=" * 66)
    print("✅ 链路跑通（图片检测部分需用真实照片肉眼确认）")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
