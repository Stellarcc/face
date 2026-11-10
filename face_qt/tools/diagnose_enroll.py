# -*- coding: utf-8 -*-
"""录入「为什么一张都没存下」诊断器（真机可用）。

背景：用户实机录入时弹窗「没有样本 / 一张都没录进去」。
界面每帧的门控提示一闪而过，事后无从追查是 G0~G5 哪一项、
还是去重 DUP 把帧全吃了。

本脚本做两件事：
  1. **实时录制诊断**：对着摄像头录 N 秒，逐帧跑与录入完全相同的
     检测→门控→去重链路，最后打印「每类结果各多少帧」的直方图，
     并给出最可能的原因与建议。
  2. **单张照片诊断**：给一张照片/一个目录，逐张打印通过与否、
     卡在哪一项、各项指标实测值 vs 阈值。

用法：
    # 摄像头（默认设备 0，录 15 秒）
    python tools/diagnose_enroll.py

    # 指定设备与时长
    python tools/diagnose_enroll.py --camera 1 --seconds 20

    # 诊断单张照片
    python tools/diagnose_enroll.py --image D:\\some\\face.jpg

    # 诊断整个目录
    python tools/diagnose_enroll.py --dir D:\\faces

★ 本脚本**不写数据库**、**不存图**，纯只读诊断，可以放心跑。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core import config as C
from core import quality_gate as gate
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from service.enroll_service import load_image_safe


# ────────────────────────────────────────────────────────────────
# 阈值速查表（打印给用户看，让他知道够不够得着）
# ────────────────────────────────────────────────────────────────
def print_thresholds() -> None:
    print("当前门控阈值（core/config.py）：")
    print(f"  亮度    BRIGHT_MIN/MAX  = {C.Quality.BRIGHT_MIN:.0f} / {C.Quality.BRIGHT_MAX:.0f}")
    print(f"  脸宽    FACE_WIDTH_MIN  = {C.Quality.FACE_WIDTH_MIN:.0f} px")
    print(f"  清晰度  SHARPNESS_MIN   = {C.Quality.SHARPNESS_MIN:.0f}")
    print(f"  倾角    EYE_TILT_MAX    = {C.Quality.EYE_TILT_MAX_DEG:.0f} °")
    print(f"  鼻偏    NOSE_OFFSET_MAX = {C.Quality.NOSE_OFFSET_MAX:.3f}")
    print(f"  置信度  SCORE_MIN       = {C.Quality.SCORE_MIN:.2f}")
    print(f"  去重    DEDUP_THRESHOLD = {C.Recognize.DEDUP_THRESHOLD:.2f}")
    print()


# ────────────────────────────────────────────────────────────────
# 单帧完整诊断（检测 + 门控 + 特征）
# ────────────────────────────────────────────────────────────────
def diagnose_frame(det: FaceDetector, rec: FaceRecognizer, frame: np.ndarray):
    """返回 (code, reason, metrics, feat)。code 与录入服务一致。"""
    faces = det.detect(frame)
    n = 0 if faces is None else len(faces)
    if n == 0:
        return "NO_FACE", "未检测到人脸", {}, None
    if n >= 2:
        return "MULTI_FACE", f"画面中有 {n} 张脸", {}, None

    row = faces[0]
    lm = det.landmarks_of(row)
    bx, by, bw, bh = det.bbox_of(row)
    score = det.score_of(row)
    roi = det.crop(frame, row)
    gr = gate.evaluate(roi, lm, bw, score)
    if not gr.ok:
        return gr.code, gr.reason, (gr.metrics or {}), None
    try:
        feat = rec.feature(frame, lm)
    except Exception as exc:
        return "ERR", f"特征提取失败: {exc}", (gr.metrics or {}), None
    return "OK", "质量合格", (gr.metrics or {}), feat


CODE_LABEL = {
    "OK": "✅ 可入库",
    "NO_FACE": "未检出人脸",
    "MULTI_FACE": "多张脸",
    "G0": "光照不合格",
    "G1": "脸太小",
    "G2": "画面模糊",
    "G3": "侧脸",
    "G4": "面部姿态异常",
    "G5": "检测置信度不足",
    "ERR": "出错",
}

ADVICE = {
    "NO_FACE": "请坐正、把脸完整放进画面中间；检查镜头是否被遮住",
    "MULTI_FACE": "请确保画面里只有你一个人",
    "G0": "请开灯，或换个不逆光的位置",
    "G1": "请坐近一些（脸宽要够 {w:.0f}px）".format(w=C.Quality.FACE_WIDTH_MIN),
    "G2": "请稳住身体、擦净镜头、改善光照",
    "G3": "请正对摄像头再录",
    "G4": "请把头摆正",
    "G5": "请把脸摆正、离镜头稍近；脸太小/太偏都会拉低置信度",
    "ERR": "看上面的具体报错",
}


def _fmt_metrics(m: dict) -> str:
    if not m:
        return ""
    order = ["brightness", "face_width", "sharpness", "eye_tilt",
             "nose_offset", "score"]
    cn = {"brightness": "亮度", "face_width": "脸宽", "sharpness": "清晰度",
          "eye_tilt": "倾角", "nose_offset": "鼻偏", "score": "置信度"}
    parts = []
    for k in order:
        if k in m and m[k] is not None:
            v = m[k]
            parts.append(f"{cn.get(k, k)}={v:.2f}" if isinstance(v, float) else f"{cn.get(k,k)}={v}")
    return " ".join(parts)


# ────────────────────────────────────────────────────────────────
# 摄像头模式
# ────────────────────────────────────────────────────────────────
def run_camera(det, rec, index: int, seconds: float) -> None:
    print(f"打开摄像头 {index} …（按 Ctrl+C 可提前结束）")
    # ★ 必须用**与真实录入完全相同**的打开路径（open_best + safe_read）：
    #   之前本脚本用 VideoCapture(index, DSHOW) + cap.set() 打开，
    #   既没配 MJPG 也违反「打开后不许 set」的原则 —— 拿到的画面比实际
    #   录入时更糊，会导致「诊断结论不可信」。诊断器必须复刻生产路径。
    from camera_device import open_best, safe_read

    cap, profile = open_best(index, fast=True)
    if cap is None:
        print("❌ 打不开摄像头。请检查设备号（--camera N）或被别的程序占用。")
        print("   已尝试的档位：")
        for a in profile.attempts:
            print(f"     {a.width}x{a.height} {a.fourcc or '-'}  ok={a.ok}")
        return

    print(f"✅ 已打开：{profile.width}x{profile.height}  "
          f"编码={profile.fourcc or '默认(YUYV)'}  后端={profile.backend}  "
          f"耗时={profile.open_elapsed:.2f}s")
    print("   ↑ 若这里不是 1280x720/MJPG，画面模糊很可能就是分辨率/编码被降级导致的")

    counts: dict[str, int] = {}
    metric_acc: dict[str, list] = {}
    last_show = 0.0
    t0 = time.time()
    total = 0
    print("\n开始采集诊断帧（不写库、不存图）…\n")
    try:
        while time.time() - t0 < seconds:
            frame = safe_read(cap)
            if frame is None:
                continue
            total += 1
            code, reason, m, feat = diagnose_frame(det, rec, frame)
            counts[code] = counts.get(code, 0) + 1
            for k, v in (m or {}).items():
                if isinstance(v, (int, float)):
                    metric_acc.setdefault(k, []).append(float(v))

            # 每 0.5 秒在终端打一行，让人看到实时波动
            now = time.time()
            if now - last_show > 0.5:
                last_show = now
                extra = _fmt_metrics(m)
                print(f"  [{total:4d}] {CODE_LABEL.get(code, code):<12} {extra}")
    except KeyboardInterrupt:
        print("\n（手动中断）")
    finally:
        cap.release()

    print_summary(counts, metric_acc, total)


def run_files(det, rec, paths: list[Path]) -> None:
    counts: dict[str, int] = {}
    metric_acc: dict[str, list] = {}
    print(f"\n逐张诊断 {len(paths)} 个文件…\n")
    for p in paths:
        img = load_image_safe(p)
        if img is None:
            print(f"  ❌ 读不出：{p.name}")
            counts["ERR"] = counts.get("ERR", 0) + 1
            continue
        code, reason, m, feat = diagnose_frame(det, rec, img)
        counts[code] = counts.get(code, 0) + 1
        for k, v in (m or {}).items():
            if isinstance(v, (int, float)):
                metric_acc.setdefault(k, []).append(float(v))
        flag = "✅" if code == "OK" else "❌"
        print(f"  {flag} {p.name:<28} {CODE_LABEL.get(code, code):<12} {_fmt_metrics(m)}")
        if code not in ("OK",):
            print(f"        └ {reason} → {ADVICE.get(code, '')}")
    print_summary(counts, metric_acc, sum(counts.values()))


def print_summary(counts: dict, metric_acc: dict, total: int) -> None:
    print("\n" + "=" * 56)
    print(f"诊断汇总：共 {total} 帧")
    print("=" * 56)
    if not counts:
        print("没有采到任何帧。")
        return
    for code, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        pct = 100.0 * n / total
        bar = "█" * int(round(pct / 2))
        print(f"  {CODE_LABEL.get(code, code):<14} {n:4d} 帧 {pct:5.1f}%  {bar}")

    # 指标实测均值 vs 阈值，一眼看出差多少
    if metric_acc:
        print("\n各指标实测（均值 / 范围）对比阈值：")
        ref = {
            "brightness": (C.Quality.BRIGHT_MIN, C.Quality.BRIGHT_MAX),
            "face_width": (C.Quality.FACE_WIDTH_MIN, None),
            "sharpness": (C.Quality.SHARPNESS_MIN, None),
            "contrast": (C.Quality.CONTRAST_MIN, None),
            "eye_tilt": (None, C.Quality.EYE_TILT_MAX_DEG),
            "nose_offset": (None, C.Quality.NOSE_OFFSET_MAX),
            "score": (C.Quality.SCORE_MIN, None),
        }
        cn = {"brightness": "亮度", "face_width": "脸宽", "sharpness": "清晰度",
              "contrast": "对比度", "eye_tilt": "倾角", "nose_offset": "鼻偏",
              "score": "置信度"}
        # 只打印与门控有关的指标（按 ref 顺序），其余（色温等）只在偏离明显时提示
        for k in list(ref.keys()):
            vals = metric_acc.get(k)
            if not vals:
                continue
            lo, hi = ref[k]
            req = ""
            if lo is not None and hi is not None:
                req = f"（要求 {lo:.2f}~{hi:.2f}）"
            elif lo is not None:
                req = f"（要求 ≥ {lo:.2f}）"
            elif hi is not None:
                req = f"（要求 ≤ {hi:.2f}）"
            mean = float(np.mean(vals))
            # 标记是否达标，让用户一眼看到红黑
            ok = True
            if lo is not None and mean < lo:
                ok = False
            if hi is not None and mean > hi:
                ok = False
            mark = "  " if ok else "❌"
            print(f"{mark}{cn.get(k,k):<6} 均值 {mean:7.2f}  "
                  f"范围 [{min(vals):.2f}, {max(vals):.2f}]{req}")

    # 找出主因
    top = max(counts.items(), key=lambda kv: kv[1])[0]
    print("\n--- 结论 ---")
    if top == "OK":
        print("✅ 帧质量没问题，正常录入应当能存下。")
        print("   若界面仍显示「没有样本」，请检查：")
        print("   ① 是否点了「开始录入」（左下 FPS 要有数字）")
        print("   ② 该学号是否已达样本上限（MAX_SAMPLES）")
        print("   ③ 是否所有帧都与刚存的样本相似度过高（DUP）—— 换个角度录")
    else:
        print(f"❌ 主要卡在「{CODE_LABEL.get(top, top)}」")
        # ★ 交叉比对其它指标，把「病因」和「症状」分开 —— 这比一句泛泛的建议有用得多
        reasons = _explain_root_cause(top, metric_acc)
        if reasons:
            for line in reasons:
                print("   " + line)
        else:
            print(f"   {ADVICE.get(top, '')}")
        print("   调整后重跑本脚本，看该项占比是否下降。")


def _explain_root_cause(top: str, metric_acc: dict) -> list[str]:
    """按主因 + 其它指标交叉，给出「真正的病因」而不是症状。

    例：清晰度低(G2) 可能是「手抖」「没对上焦」「光照不足导致降噪涂抹」三种，
    它们的指纹不同，处置也完全不同。这里按指标组合区分。
    """
    def mean(k, default=None):
        v = metric_acc.get(k)
        return float(np.mean(v)) if v else default

    bright = mean("brightness")
    sharp = mean("sharpness")
    contrast = mean("contrast")
    face_w = mean("face_width")
    out: list[str] = []

    if top == "G2":
        # 清晰度不够 —— 分三种典型病因
        if bright is not None and bright < C.Quality.BRIGHT_MIN:
            out.append("病因：画面偏暗。低光下摄像头会拉长曝光 + 强力降噪，")
            out.append("      清晰度必然被抹平 —— **先开灯**，不要擦镜头。")
        elif bright is not None and bright > C.Quality.BRIGHT_MAX:
            out.append("病因：画面过曝。高光溢出会吃掉边缘细节 —— 请背对光源。")
        elif contrast is not None and contrast < C.Quality.CONTRAST_MIN:
            out.append(f"病因：对比度偏低（{contrast:.1f} < {C.Quality.CONTRAST_MIN:.0f}）。")
            out.append("      画面发灰、层次不清 —— 通常也是光照方向/强度的问题。")
        elif face_w is not None and face_w > 300:
            out.append(f"病因：脸很大（{face_w:.0f}px）却依然糊 —— 基本排除「脸太小信息量不足」。")
            out.append("      高概率是这几种：① 镜头没对上焦（试试点一下/手动对焦）")
            out.append("      ② 手抖/人动造成的运动模糊（坐稳、别晃动）")
            out.append("      ③ 摄像头本身像素/光圈较差（换个好点的摄像头）")
        else:
            out.append("病因：清晰度不足。请依次排查：坐稳别动 → 擦净镜头 → 改善光照。")
        out.append(f"      参考：本机实测清晰度需 ≥ {C.Quality.SHARPNESS_MIN:.0f}，"
                   f"当前均值 {sharp:.1f}" if sharp is not None else "")
        return [l for l in out if l]

    if top == "G5":
        out.append("病因：检测置信度不足。常见于脸偏、遮挡、或脸在画面边缘。")
        out.append("      请把脸摆正、放到画面中央，离镜头稍近一些。")
        return out

    if top == "G1":
        out.append(f"病因：脸太小（要求 ≥ {C.Quality.FACE_WIDTH_MIN:.0f}px）。请坐近摄像头。")
        return out

    if top == "G0":
        out.append("病因：光照不在可用区间，请调整光源位置与强度。")
        return out

    if top == "G3":
        out.append("病因：侧脸/倾斜过大。请正对摄像头，让双眼水平。")
        return out

    if top == "G4":
        out.append("病因：头部姿态偏离（鼻子偏出中线）。请把头摆正。")
        return out

    if top == "NO_FACE":
        out.append("病因：一帧都没检出人脸。请确认镜头没被遮挡、脸在画面内、且光线够。")
        return out

    return out


# ────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="录入失败诊断器（只读，不写库）")
    ap.add_argument("--camera", type=int, default=0, help="摄像头设备号，默认 0")
    ap.add_argument("--seconds", type=float, default=15.0, help="采集秒数，默认 15")
    ap.add_argument("--image", type=str, default="", help="诊断单张照片")
    ap.add_argument("--dir", type=str, default="", help="诊断一个目录下的所有图片")
    args = ap.parse_args()

    print("=== 录入诊断器 ===\n")
    print_thresholds()

    det = FaceDetector()
    rec = FaceRecognizer()

    if args.image:
        run_files(det, rec, [Path(args.image)])
    elif args.dir:
        d = Path(args.dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(p for p in d.iterdir()
                       if p.is_file() and p.suffix.lower() in exts)
        if not files:
            print(f"目录里没有图片：{d}")
            return
        run_files(det, rec, files)
    else:
        run_camera(det, rec, args.camera, args.seconds)


if __name__ == "__main__":
    main()
