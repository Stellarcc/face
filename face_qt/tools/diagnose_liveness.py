"""活体检测真机标定 / 排障（只读，不写库）。

设计依据：core/liveness.py、config.Liveness。

为什么需要它：
    `YAW_THRESHOLD` / `MOUTH_DELTA` 这两个阈值**因人而异**，靠拍脑袋定不准。
    本脚本在真实摄像头上实时显示「带符号 yaw / 张嘴增量」，并统计你
    「转头 / 张嘴」能做到的幅度，据此给出阈值建议 —— 沿用项目一贯的
    「阈值必须从实测分布推导」原则（与清晰度阈值 SHARPNESS_MIN 同源）。

怎么用：
    D:\\face\\face_qt\\.venv\\Scripts\\python.exe tools\\diagnose_liveness.py
    （可选）--index 1 换摄像头；--mirror 打开镜像预览

流程：先静止 3 秒 → 分别做「向左转头 / 向右转头 / 张嘴」→ 按 q 看建议值。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core import config as C
from core.detector import FaceDetector
from core.liveness import ACTION_CN, LivenessSession, mouth_open_ratio, signed_yaw
import camera_device as cam


def _put(canvas, text, org, size=22, color=(255, 255, 255)):
    """写文字（含中文走 PIL）。"""
    try:
        from cn_text import put_chinese_text
        put_chinese_text(canvas, text, (int(org[0]), int(org[1])), size=size, color=color)
        return
    except Exception:
        pass
    cv2.putText(canvas, text.encode("ascii", "ignore").decode() or "?",
                (int(org[0]), int(org[1]) + size), cv2.FONT_HERSHEY_SIMPLEX,
                size / 34.0, color, 2, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--mirror", action="store_true", help="镜像预览（像照镜子）")
    args = ap.parse_args()

    cap, prof = cam.open_best(args.index, fast=True)
    if cap is None:
        print(f"❌ 摄像头 {args.index} 打不开：{prof.resolution} {prof.backend}")
        return 2
    print(f"✅ 摄像头已打开 {prof.resolution} {prof.backend}")

    det = FaceDetector()
    sess = LivenessSession()
    print(f"本次动作：{ACTION_CN[sess.current_action]}")

    yaw_pos = yaw_neg = 0.0
    mouth_floor = float("inf")
    mouth_exc = 0.0
    n_face = n_total = 0

    while True:
        frame = cam.safe_read(cap)
        if frame is None:
            continue
        if args.mirror:
            frame = cv2.flip(frame, 1)
        n_total += 1

        faces = det.detect(frame)
        yaw = mouth = 0.0
        if faces is not None and len(faces) > 0:
            n_face += 1
            # 取最大脸
            idx = max(range(len(faces)),
                      key=lambda i: det.bbox_of(faces[i])[2] * det.bbox_of(faces[i])[3])
            row = faces[idx]
            lm = det.landmarks_of(row)
            _x, _y, bw, bh = det.bbox_of(row)
            yaw = signed_yaw(lm, float(bw))
            mouth = mouth_open_ratio(lm, float(bh))
            # 统计幅度（用于给阈值建议）
            yaw_pos = max(yaw_pos, yaw)
            yaw_neg = max(yaw_neg, -yaw)
            mouth_floor = min(mouth_floor, mouth)
            mouth_exc = max(mouth_exc, mouth - mouth_floor)
            st = sess.update(lm, float(bw), float(bh))
            frame = det.draw(frame, faces)
            hint = st.hint
        else:
            hint = "未检测到人脸"

        _put(frame, hint, (24, 30), size=30, color=(0, 200, 255))
        _put(frame, f"yaw={yaw:+.3f}  mouth={mouth:.3f}", (24, 74), size=20)
        _put(frame, f"建议阈值 yaw={C.Liveness.YAW_THRESHOLD} "
                   f"mouth_delta={C.Liveness.MOUTH_DELTA}", (24, 102), size=18)
        _put(frame, "按 q 退出并查看标定建议", (24, 130), size=18, color=(200, 200, 200))

        cv2.imshow("liveness calibrate", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n================ 标定建议 ================")
    print(f"有效帧 {n_total}，其中有人脸 {n_face}")
    print(f"最大右偏 yaw = {yaw_pos:+.3f}   最大左偏 yaw = {-yaw_neg:+.3f}")
    print(f"张嘴最大增量 = {mouth_exc:.3f}")
    if yaw_pos > 0 or yaw_neg > 0:
        peak = max(yaw_pos, yaw_neg)
        print(f"\n· YAW_THRESHOLD 建议 ≈ {max(0.08, peak * 0.5):.3f}"
              f"  （取峰值一半左右，当前 config = {C.Liveness.YAW_THRESHOLD}）")
    if mouth_exc > 0:
        print(f"· MOUTH_DELTA  建议 ≈ {max(0.02, mouth_exc * 0.5):.3f}"
              f"  （取峰值一半左右，当前 config = {C.Liveness.MOUTH_DELTA}）")
    print("提示：阈值宁可略松，太紧会误拦真人；改 core/config.py 的 class Liveness。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
