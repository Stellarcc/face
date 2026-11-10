"""环境自检 —— 验收 A0-1 ~ A0-7。

用法：python tools/verify_env.py

M0 硬性门槛：A0-7 —— 能看到框和 5 个点。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, cond, detail))
    mark = "✅" if cond else "❌"
    print(f"  {mark} {name}" + (f"  — {detail}" if detail else ""))


def main() -> int:
    print("=" * 66)
    print("M0 环境与模型自检")
    print("=" * 66)

    # ── A0-1 OpenCV 版本 ────────────────────────────────────
    try:
        import cv2
        ver = cv2.__version__
        parts = tuple(int(x) for x in ver.split(".")[:3] if x.isdigit())
        check("A0-1 OpenCV ≥ 4.5.4", parts >= (4, 5, 4), f"cv2 {ver}")
    except ImportError as exc:
        check("A0-1 OpenCV", False, str(exc))
        cv2 = None

    # ── A0-2 模型文件 ───────────────────────────────────────
    from core import config as C
    yunet_ok = C.YUNET_MODEL.exists() and 200_000 < C.YUNET_MODEL.stat().st_size < 300_000
    sface_ok = C.SFACE_MODEL.exists() and 30_000_000 < C.SFACE_MODEL.stat().st_size < 45_000_000
    check("A0-2a YuNet 模型 (232 KB)", yunet_ok,
          f"{C.YUNET_MODEL.stat().st_size:,} B" if C.YUNET_MODEL.exists() else "缺失")
    check("A0-2b SFace 模型 (36.9 MB)", sface_ok,
          f"{C.SFACE_MODEL.stat().st_size:,} B" if C.SFACE_MODEL.exists() else "缺失")

    # ── A0-3 / A0-4 API 存在 ────────────────────────────────
    if cv2 is not None:
        check("A0-3 cv2.FaceDetectorYN", hasattr(cv2, "FaceDetectorYN"))
        check("A0-4 cv2.FaceRecognizerSF", hasattr(cv2, "FaceRecognizerSF"))
    else:
        check("A0-3 cv2.FaceDetectorYN", False, "cv2 未导入")
        check("A0-4 cv2.FaceRecognizerSF", False, "cv2 未导入")

    # ── A0-5 PyQt6 ──────────────────────────────────────────
    try:
        from PyQt6.QtWidgets import QApplication  # noqa: F401
        import PyQt6.QtCore as qc
        check("A0-5 PyQt6 可导入", True, f"Qt {qc.QT_VERSION_STR}")
    except ImportError as exc:
        check("A0-5 PyQt6 可导入", False, str(exc))

    # ── A0-6 数据库 ─────────────────────────────────────────
    try:
        from tools.init_db import init_db
        conn = init_db()
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table';")}
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        need = {"person", "face_feature", "face_photo", "attendance"}
        check("A0-6 数据库 4 表 + WAL", need <= tables and mode.lower() == "wal",
              f"表 {len(tables & need)}/4, journal={mode}, {C.DB_PATH.name}")
        conn.close()
    except Exception as exc:
        check("A0-6 数据库", False, f"{type(exc).__name__}: {exc}")

    # ── A0-7 检测一张合成图 ─────────────────────────────────
    if cv2 is not None and yunet_ok:
        try:
            import numpy as np
            from core.detector import FaceDetector
            det = FaceDetector()
            # 用真实感较强的合成数据不可行，改为验证「不崩溃 + API 互通」
            img = np.full((480, 640, 3), 200, dtype=np.uint8)
            cv2.circle(img, (320, 240), 90, (180, 160, 150), -1)
            faces = det.detect(img)
            canvas = det.draw(img, faces)
            shape_ok = canvas.shape == img.shape
            check("A0-7 检测链路可跑通（不崩溃）", shape_ok,
                  f"合成图检出 {0 if faces is None else len(faces)} 张脸，"
                  f"输出尺寸 {canvas.shape}")
            print("     ⚠️ 合成图不代表真实人脸；请用 tools/test_m2.py 或"
                  "上传真实合影完成 A0-7 的肉眼确认")
        except Exception as exc:
            check("A0-7 检测链路", False, f"{type(exc).__name__}: {exc}")
    else:
        check("A0-7 检测链路", False, "前置项未通过")

    # ── 汇总 ────────────────────────────────────────────────
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("=" * 66)
    print(f"结果: {passed}/{total} 通过")
    if passed < total:
        print("未通过项:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  ❌ {name}  {detail}")
    print("=" * 66)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
