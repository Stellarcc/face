# -*- coding: utf-8 -*-
"""性能剖析：测识别/录入每帧各环节的耗时，定位卡顿瓶颈。

用库里的**真实照片**（不是合成脸），按预览分辨率测。
"""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C                # noqa: E402
from core import quality_gate as gate       # noqa: E402
from core.detector import FaceDetector      # noqa: E402
from core.matcher import Matcher            # noqa: E402
from core.recognizer import FaceRecognizer  # noqa: E402
from repository import db as rdb, feature_repo  # noqa: E402
from service.enroll_service import load_image_safe  # noqa: E402

PH = Path(r"D:\face\face_data\photos")
raw = next(iter(PH.glob("202311619/*_raw.jpg")))
img0 = load_image_safe(raw)
print("原图尺寸:", img0.shape, "| 文件:", raw.name)


def resize_w(img, w):
    h, ww = img.shape[:2]
    if ww <= w:
        return img
    return cv2.resize(img, (w, int(h * w / ww)), interpolation=cv2.INTER_AREA)


det = FaceDetector()
rec = FaceRecognizer()


def bench(fn, n=30, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


print("\n============ 按「预览宽度」测各环节耗时 ============")
for W in (1280, 960, 640, 480):
    im = resize_w(img0, W)
    faces = det.detect(im)
    nf = 0 if faces is None else len(faces)
    print(f"\n--- 预览宽 {W} → 实际 {im.shape[1]}x{im.shape[0]}，检出 {nf} 张脸 ---")
    med, lo, hi = bench(lambda: det.detect(im))
    print(f"  detect        : 中位 {med:6.1f} ms   (min {lo:.1f} / max {hi:.1f})")
    if faces is not None and len(faces):
        row = faces[0]
        lm = det.landmarks_of(row)
        bw = float(det.bbox_of(row)[2])
        sc = det.score_of(row)
        roi = det.crop(im, row)
        med, _, _ = bench(lambda: gate.evaluate(roi, lm, bw, sc))
        print(f"  gate G0~G5    : 中位 {med:6.1f} ms")
        med, _, _ = bench(lambda: rec.feature(im, lm))
        print(f"  feature(SFace): 中位 {med:6.1f} ms")
        med, _, _ = bench(lambda: rec.align(im, lm))
        print(f"  align(Umeyama): 中位 {med:6.1f} ms")

print("\n============ 匹配（与人数无关地测） ============")
conn = rdb.connect()
feats, meta = feature_repo.load_gallery(conn)
m = Matcher()
m.set_gallery(feats, meta)
print(f"gallery: {m.n_features} 行 / {m.n_persons} 人")
if m.n_features:
    q = feats[0]
    med, lo, hi = bench(lambda: m.match(q), n=100)
    print(f"  match (1:N)   : 中位 {med:6.2f} ms  (min {lo:.2f} / max {hi:.2f})")

print("\n============ 图像转换（UI 侧） ============")
try:
    from PyQt6.QtCore import QSize, Qt
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])   # QPixmap 必须要它
    from image_utils import bgr_to_qpixmap
    im = resize_w(img0, 960)
    med, _, _ = bench(lambda: bgr_to_qpixmap(im, 0), n=20)
    print(f"  bgr_to_qpixmap         : 中位 {med:6.1f} ms")
    _pm = bgr_to_qpixmap(im, 0)
    med, _, _ = bench(lambda: _pm.scaled(
        QSize(700, 400), Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation), n=20)
    print(f"  + scaled(Smooth 700x400): 中位 {med:6.1f} ms  ← 每帧都做一次")
    med, _, _ = bench(lambda: _pm.scaled(
        QSize(700, 400), Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.FastTransformation), n=20)
    print(f"  + scaled(Fast   700x400): 中位 {med:6.1f} ms  （画质略糙，可换）")
except Exception as exc:
    print("  测不了:", exc)

print("\n============ 中文绘制（每帧 HUD 的主要开销） ============")
from cn_text import put_chinese_text   # noqa: E402

im = resize_w(img0, 960).copy()
med, lo, hi = bench(lambda: put_chinese_text(im, "人脸 1", (16, 62), size=21), n=50)
print(f"  单次 put_chinese_text : 中位 {med:6.2f} ms  (min {lo:.2f} / max {hi:.2f})")
_hud = [("FPS 30.0", (16, 32)), ("人脸 1", (16, 62)), ("识别：张明", (16, 92)),
        ("识别对象", (300, 200)), ("非识别对象", (500, 200))]
med, _lo, _hi = bench(lambda: [put_chinese_text(im, t, o, size=21) for t, o in _hud],
                      n=20)
print(f"  一帧 5 处中文（真实 HUD 场景）: 中位 {med:6.2f} ms")

print("\n============ 活体（M7）每帧开销 ============")
from core.liveness import LivenessSession   # noqa: E402

im = resize_w(img0, 960)
_f = det.detect(im)
if _f is not None and len(_f):
    _lm = det.landmarks_of(_f[0])
    _bw, _bh = float(det.bbox_of(_f[0])[2]), float(det.bbox_of(_f[0])[3])
    _sc = det.score_of(_f[0])
    _roi = det.crop(im, _f[0])
    _sess = LivenessSession(n_actions=1)
    med, _lo, _hi = bench(lambda: _sess.update(_lm, _bw, _bh), n=200)
    print(f"  liveness.update    : 中位 {med * 1000:6.1f} µs  （纯几何运算，可忽略）")
    med, _lo, _hi = bench(lambda: (_sess.refresh_pass(), _sess.update(_lm, _bw, _bh)),
                          n=200)
    print(f"  含 refresh_pass    : 中位 {med * 1000:6.1f} µs  （打卡冷却续期）")
    # 免做动作探测 = 门控 + 特征 + 匹配（_courtesy_skip_challenge 的组成）
    med, _lo, _hi = bench(
        lambda: (gate.evaluate(_roi, _lm, _bw, _sc), rec.feature(im, _lm)), n=20)
    print(f"  免做动作探测       : 中位 {med:6.1f} ms / 次，"
          f"每 {5} 帧一次 → 摊薄 {med / 5:.1f} ms/帧")
    print("     （仅当「活体待完成 + 本时段已有人打过卡」时才探测；")
    print("       日常识别冷却期为快路径，不付这份成本）")

print("\n============ 每帧预算参考 ============")
print("  30 FPS → 每帧 33 ms ｜ 20 FPS → 50 ms ｜ 15 FPS → 66 ms")
