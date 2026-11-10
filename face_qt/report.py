"""体检报告 —— 采样累积 + 分位数统计 + 准入判据 + 报告生成。

设计依据：人脸识别系统_设计方案.md 3.4 节 / 实施方案 M1

产出物（四样，缺一不可）：
    ① 设备档案   —— 出问题时能对比
    ② 质量基线   —— 这是「正常」的定义
    ③ 准入判据   —— 从实测分布推出的合格线
    ④ 一键复现命令
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import face_metrics as metrics
from core import config as C


# ============================================================
# 采样累积
# ============================================================
@dataclass
class Sampler:
    """累积采样样本，只统计「有人脸」的帧。"""

    total_frames: int = 0
    valid_frames: int = 0
    t_start: float = field(default_factory=time.time)
    sharp_list: list[float] = field(default_factory=list)
    bright_list: list[float] = field(default_factory=list)
    contrast_list: list[float] = field(default_factory=list)
    width_list: list[float] = field(default_factory=list)
    tilt_list: list[float] = field(default_factory=list)
    nose_list: list[float] = field(default_factory=list)
    score_list: list[float] = field(default_factory=list)
    multi_face_frames: int = 0

    # --------------------------------------------------------
    def add_frame(self, n_faces: int, m: metrics.Metrics | None) -> None:
        self.total_frames += 1
        if n_faces <= 0 or m is None:
            return
        self.valid_frames += 1
        if n_faces >= 2:
            self.multi_face_frames += 1
        self.sharp_list.append(m.sharpness)
        self.bright_list.append(m.brightness)
        self.contrast_list.append(m.contrast)
        self.width_list.append(m.face_width)
        self.tilt_list.append(m.eye_tilt)
        self.nose_list.append(m.nose_offset)
        self.score_list.append(m.score)

    # --------------------------------------------------------
    @property
    def duration(self) -> float:
        return time.time() - self.t_start

    @property
    def detect_rate(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.valid_frames / self.total_frames

    def stats(self) -> dict:
        return {
            "sharpness": metrics.percentiles(self.sharp_list),
            "brightness": metrics.percentiles(self.bright_list),
            "contrast": metrics.percentiles(self.contrast_list),
            "face_width": metrics.percentiles(self.width_list),
            "eye_tilt": metrics.percentiles(self.tilt_list),
            "nose_offset": metrics.percentiles(self.nose_list),
            "score": metrics.percentiles(self.score_list),
        }


# ============================================================
# 准入判据（从实测分布推导，不拍脑袋）
# ============================================================
def derive_thresholds(stats: dict) -> dict:
    """从实测 P10 推导建议阈值。

    为什么不用「理想值」（清晰 ~315）当阈值：
        理想值来自清晰的真实人脸照片，笔记本内置摄像头永远达不到，
        会导致门控永远报「不合格」、形同虚设。
    建议阈值 = P10 × 0.8 —— 放过最差那一成中的大部分。
    """
    sharp_p10 = stats["sharpness"]["p10"]
    bright = stats["brightness"]
    width_p10 = stats["face_width"]["p10"]

    return {
        "sharpness_min": round(max(15.0, sharp_p10 * 0.8), 1),
        "brightness_range": (
            round(max(20.0, bright["p10"] * 0.75), 1),
            round(min(240.0, bright["p90"] * 1.2), 1),
        ),
        "face_width_min": round(max(60.0, width_p10 * 0.8), 1),
        "based_on": f"清晰度 P10={sharp_p10:.1f}，脸宽 P10={width_p10:.0f}px",
    }


# ============================================================
# 评级
# ============================================================
def overall_grade(profile, stats: dict, detect_rate: float) -> tuple[str, list[str]]:
    """综合评级 A~D + 主要问题清单（每条带可执行处置）。"""
    problems: list[str] = []
    score = 0

    w, h = profile.width, profile.height
    if w >= 1280 and h >= 720:
        score += 2
    elif w >= 960:
        score += 1
        problems.append(f"分辨率 {w}×{h} 偏低（未达 1280×720）→ 检查驱动或换后端")
    else:
        problems.append(f"分辨率仅 {w}×{h}，人脸细节不足 → 用 CAP_DSHOW + 构造参数传入")

    bright_med = stats["brightness"]["median"]
    if bright_med < C.Quality.BRIGHT_MIN:
        problems.append(f"亮度中位 {bright_med:.0f} 偏低（<{C.Quality.BRIGHT_MIN:.0f}）"
                        f"→ 光照不足，请开灯 / 转向光源")
    elif bright_med > C.Quality.BRIGHT_MAX:
        problems.append(f"亮度中位 {bright_med:.0f} 偏高（>{C.Quality.BRIGHT_MAX:.0f}）"
                        f"→ 画面过曝，请背对光源")
    else:
        score += 2

    sharp_med = stats["sharpness"]["median"]
    if sharp_med >= C.Quality.SHARPNESS_GOOD:
        score += 3
    elif sharp_med >= C.Quality.SHARPNESS_MIN:
        score += 2
    elif bright_med < C.Quality.BRIGHT_MIN:
        problems.append(f"清晰度中位 {sharp_med:.0f} 低，但亮度也不足 → "
                        f"病因是没光，先开灯（不要擦镜头）")
    else:
        score += 1
        problems.append(f"清晰度中位 {sharp_med:.0f} 偏低（<{C.Quality.SHARPNESS_MIN:.0f}）"
                        f"→ 画面模糊，请稳住 / 擦净镜头")

    width_med = stats["face_width"]["median"]
    if width_med >= C.Quality.FACE_WIDTH_TARGET:
        score += 2
    elif width_med >= C.Quality.FACE_WIDTH_MIN:
        score += 1
        problems.append(f"脸宽中位 {width_med:.0f}px 偏小 → 使用时请靠近摄像头")
    else:
        problems.append(f"脸宽中位 {width_med:.0f}px 过小（<{C.Quality.FACE_WIDTH_MIN:.0f}）"
                        f"→ 用户离屏太远，需 UI 尺寸条引导")

    if detect_rate >= C.Quality.DETECT_RATE_MIN:
        score += 2
    else:
        problems.append(f"人脸检出率 {detect_rate:.0%} < {C.Quality.DETECT_RATE_MIN:.0%}"
                        f"→ 人脸未稳定在画面中")

    if profile.open_elapsed > C.Camera.OPEN_TIMEOUT_SEC:
        problems.append(f"打开耗时 {profile.open_elapsed:.1f}s 偏长 → 后端选择不当")

    if not problems:
        return "A", []
    if score >= 9:
        return "B", problems
    if score >= 5:
        return "C", problems
    return "D", problems


# ============================================================
# 报告生成
# ============================================================
def build_report(sampler: Sampler, profile, fps: float,
                 fourcc: str = "") -> str:
    """生成完整体检报告文本。"""
    stats = sampler.stats()
    th = derive_thresholds(stats)
    grade, problems = overall_grade(profile, stats, sampler.detect_rate)

    L: list[str] = []
    add = L.append

    add("=" * 68)
    add("            摄像头设备体检报告")
    add("=" * 68)
    add(f"生成时间        : {datetime.now():%Y-%m-%d %H:%M:%S}")
    add("")

    # ── 采样概况 ────────────────────────────────────────────
    add("【采样概况】")
    add("-" * 68)
    add(f"总帧数          : {sampler.total_frames}")
    add(f"有效帧(有人脸)  : {sampler.valid_frames}")
    add(f"人脸检出率      : {sampler.detect_rate:.1%}"
        f"  {'✅' if sampler.detect_rate >= C.Quality.DETECT_RATE_MIN else '⚠️ 低于 90%'}")
    add(f"多人同框帧数    : {sampler.multi_face_frames}")
    add(f"采样时长        : {sampler.duration:.1f} 秒")
    add("")

    # ── 设备档案 ────────────────────────────────────────────
    add("【设备档案】")
    add("-" * 68)
    if profile is not None:
        add(f"设备 index      : {profile.index}")
        add(f"采集后端        : {profile.backend}")
        add(f"实际分辨率      : {profile.resolution}")
        add(f"编码格式        : {fourcc or profile.fourcc or '默认(YUYV)'}")
        add(f"实测帧率        : {fps:.1f} FPS"
            f"  {'✅' if fps >= 15 else '⚠️ 低于 15'}")
        add(f"打开耗时        : {profile.open_elapsed:.2f} 秒")
    add("")

    # ── 分辨率探测过程 ──────────────────────────────────────
    if profile is not None and profile.attempts:
        add("【分辨率探测过程】")
        add("-" * 68)
        for a in profile.attempts:
            add("  " + str(a))
        hw = profile.hw_limit
        add(f"  → 硬件上限：{hw[0]} × {hw[1]}")
        add("")

    # ── 图像质量基线 ────────────────────────────────────────
    add("【图像质量（分位数）】")
    add("-" * 68)
    add(f"{'指标':<12}{'P10':>10}{'中位':>10}{'P90':>10}{'评级':>8}")
    rows = [
        ("清晰度", "sharpness", (C.Quality.SHARPNESS_GOOD, C.Quality.SHARPNESS_MIN, 0)),
        ("亮度", "brightness", (160, C.Quality.BRIGHT_MIN, 0)),
        ("对比度", "contrast", (60, C.Quality.CONTRAST_MIN, 0)),
        ("脸宽(px)", "face_width", (C.Quality.FACE_WIDTH_TARGET, C.Quality.FACE_WIDTH_MIN, 0)),
        ("检测置信度", "score", (0.95, C.Quality.SCORE_MIN, 0)),
    ]
    for label, key, thr in rows:
        s = stats[key]
        g = metrics.grade(s["median"], thr)
        add(f"{label:<12}{s['p10']:>10.1f}{s['median']:>10.1f}{s['p90']:>10.1f}{g:>8}")
    add("")

    # ── 姿态（参考） ────────────────────────────────────────
    add("【姿态分布（仅供参考）】")
    add("-" * 68)
    for label, key in (("眼睛倾角(°)", "eye_tilt"), ("鼻偏比例", "nose_offset")):
        s = stats[key]
        add(f"{label:<12}{s['p10']:>10.2f}{s['median']:>10.2f}{s['p90']:>10.2f}")
    add("")

    # ── 综合评级 ────────────────────────────────────────────
    add("【综合评级】")
    add("-" * 68)
    add(f"  评级：{grade} 级")
    add("")

    # ── 主要问题 ────────────────────────────────────────────
    add("【主要问题（按影响排序）】")
    add("-" * 68)
    if problems:
        for i, p in enumerate(problems, 1):
            add(f"  {i}. {p}")
    else:
        add("  无。设备输入源合格，可直接进入人脸检测环节。")
    add("")

    # ── 建议阈值（算出来的） ────────────────────────────────
    add("【建议准入判据（从实测 P10 推导，非拍脑袋）】")
    add("-" * 68)
    add(f"  清晰度阈值      : ≥ {th['sharpness_min']}")
    add(f"  亮度区间        : {th['brightness_range'][0]} ~ {th['brightness_range'][1]}")
    add(f"  脸宽阈值        : ≥ {th['face_width_min']} px")
    add(f"  依据            : {th['based_on']}")
    add("")
    add("  提示：这些是【建议起点】，最终以五连测的可分性数据定档。")
    add("")

    # ── 下一步 ──────────────────────────────────────────────
    add("【下一步】")
    add("-" * 68)
    if grade in ("A", "B"):
        add("  1. 设备合格，可进入 M2 人脸检测验收")
        add("  2. 把建议阈值同步到 core/config.py 的 Quality 类")
    else:
        add("  1. 先按上面「主要问题」逐条处置，然后重测")
        add("  2. 重测通过后再进入 M2")
    add("")
    add("【一键复现】")
    add("-" * 68)
    add("  python device_check.py            # 图形界面体检")
    add("  python tools/verify_env.py         # 环境与模型自检")
    add("")
    add("=" * 68)

    return "\n".join(L)


def save_report(text: str) -> Path:
    """导出报告到 output/camera_report_YYYYmmdd_HHMMSS.txt。"""
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUTPUT_DIR / f"camera_report_{datetime.now():%Y%m%d_%H%M%S}.txt"
    path.write_text(text, encoding="utf-8")
    return path
