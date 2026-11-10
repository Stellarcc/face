"""M1 设备体检自检 —— 不打开真实摄像头也能验证逻辑。

用法：python tools/test_m1.py

覆盖：
  · 后端常量与名称映射
  · OpenResult / DeviceProfile 的数据结构
  · 准入判据推导（从 P10 算，不是硬编码）
  · 报告生成完整性
  · 分位数统计
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

import camera_device as cam
import face_metrics as metrics
import report as report_mod
from core import config as C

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


def main() -> int:
    print("=" * 66)
    print("M1 设备体检自检")
    print("=" * 66)

    # ── 后端映射 ────────────────────────────────────────────
    print("\n[后端选择]")
    check("DSHOW 常量可得", cam._backend_flag("DSHOW") != 0,
          f"flag={cam._backend_flag('DSHOW')}")
    check("后端名回显", cam.backend_name(cam._backend_flag("DSHOW")) == "DSHOW")
    check("未知后端退回 ANY",
          cam._backend_flag("XXXX") == cv2.CAP_ANY)

    # ── 数据结构 ────────────────────────────────────────────
    print("\n[数据结构]")
    r = cam.OpenResult(1280, 720, "MJPG", "DSHOW", True, 1.2)
    check("OpenResult.resolution", r.resolution == "1280×720")
    check("OpenResult 成功标记", r.ok and "✅" in str(r))

    p = cam.DeviceProfile(index=0)
    p.attempts = [
        cam.OpenResult(1280, 720, "MJPG", "DSHOW", False, 0.8, "驱动降级"),
        cam.OpenResult(1280, 720, "MJPG", "DSHOW", True, 1.2),
        cam.OpenResult(640, 480, "", "DSHOW", True, 0.9),
    ]
    check("hw_limit 取成功档中最大", p.hw_limit == (1280, 720), str(p.hw_limit))
    check("设备档案可导出文本", "实际分辨率" in p.as_text())

    # ── 分位数 ──────────────────────────────────────────────
    print("\n[分位数统计]")
    vals = [float(x) for x in range(1, 101)]        # 1..100
    st = metrics.percentiles(vals)
    # numpy 线性插值：1..100 的 P10 = 1 + 0.1*(100-1) = 10.9
    check("P10 ≈ 10.9", abs(st["p10"] - 10.9) < 0.2, f"{st['p10']:.2f}")
    check("中位 ≈ 50.5", abs(st["median"] - 50.5) < 0.2, f"{st['median']:.2f}")
    check("P90 ≈ 90.1", abs(st["p90"] - 90.1) < 0.2, f"{st['p90']:.2f}")
    check("空列表安全", metrics.percentiles([])["n"] == 0)

    # ── 准入判据（关键：必须是算出来的） ────────────────────
    print("\n[准入判据推导]")
    fake_stats = {
        "sharpness": {"p10": 19.0, "median": 20.0, "p90": 25.0},
        "brightness": {"p10": 60.0, "median": 120.0, "p90": 180.0},
        "face_width": {"p10": 200.0, "median": 290.0, "p90": 330.0},
    }
    th = report_mod.derive_thresholds(fake_stats)
    # 19 × 0.8 = 15.2
    check("清晰度阈值 = P10×0.8", abs(th["sharpness_min"] - 15.2) < 0.2,
          f"{th['sharpness_min']}")
    check("阈值非硬编码（随输入变化）",
          th["sharpness_min"] != C.Quality.SHARPNESS_MIN,
          f"推导值 {th['sharpness_min']} ≠ 配置值 {C.Quality.SHARPNESS_MIN}")
    check("亮度区间有下限", th["brightness_range"][0] > 0,
          str(th["brightness_range"]))
    check("脸宽阈值 = P10×0.8", abs(th["face_width_min"] - 160.0) < 0.2,
          f"{th['face_width_min']}")

    # 换一组输入，阈值应变化（证明不是写死的）
    fake2 = dict(fake_stats)
    fake2["sharpness"] = {"p10": 100.0, "median": 120.0, "p90": 150.0}
    th2 = report_mod.derive_thresholds(fake2)
    check("换输入阈值随之变化", th2["sharpness_min"] != th["sharpness_min"],
          f"{th['sharpness_min']} → {th2['sharpness_min']}")

    # ── 报告生成 ────────────────────────────────────────────
    print("\n[报告生成]")
    sampler = report_mod.Sampler()
    # 精确构造：100 帧，其中 95 帧有人脸 → 检出率 95%
    for i in range(100):
        if i < 95:
            sampler.add_frame(1, metrics.Metrics(
                sharpness=18.0 + i * 0.1, brightness=120.0, contrast=45.0,
                face_width=280.0, eye_tilt=3.0, nose_offset=0.03, score=0.95))
        else:
            sampler.add_frame(0, None)
    prof = cam.DeviceProfile(index=0, backend="DSHOW", width=1280, height=720,
                             fourcc="MJPG", open_elapsed=0.76)
    prof.attempts = [cam.OpenResult(1280, 720, "MJPG", "DSHOW", True, 1.2)]
    text = report_mod.build_report(sampler, prof, fps=28.5)

    for section in ["采样概况", "设备档案", "分辨率探测过程", "图像质量",
                    "姿态分布", "综合评级", "主要问题", "建议准入判据",
                    "下一步", "一键复现"]:
        check(f"报告含「{section}」", section in text)

    check("检出率 95% 正确显示", "95.0%" in text and "人脸检出率" in text)
    check("硬件上限 1280×720", "1280 × 720" in text)
    check("每条问题带 → 处置",
          "→" in text or "无。" in text)

    # 暗光场景：应提示开灯，且明确「不要擦镜头」
    dark = report_mod.Sampler()
    for _ in range(50):
        dark.add_frame(1, metrics.Metrics(
            sharpness=5.0, brightness=30.0, contrast=20.0, face_width=280.0,
            score=0.9))
    t2 = report_mod.build_report(dark, prof, fps=28.0)
    check("暗光提示「开灯」", "开灯" in t2 or "光源" in t2)
    # ★ 语义检查：暗光下的清晰度低，必须归因到「没光」而不是「拍糊」
    #   报告里出现「擦镜头」只允许是「不要擦镜头」这种否定形式
    dark_sec = t2.split("主要问题")[1].split("建议准入判据")[0] \
        if "主要问题" in t2 else ""
    misled = "擦镜头" in dark_sec and "不要擦镜头" not in dark_sec
    check("暗光不误归因「拍糊」", not misled,
          "归因正确（指向没光）" if not misled else "误把没光当成拍糊")

    # ── 导出 ────────────────────────────────────────────────
    print("\n[报告导出]")
    path = report_mod.save_report(text)
    check("报告已写盘", path.exists() and path.stat().st_size > 500,
          f"{path.name} ({path.stat().st_size:,} B)")

    # ── 配置完整性 ──────────────────────────────────────────
    print("\n[配置]")
    for name in ("BRIGHT_MIN", "BRIGHT_MAX", "SHARPNESS_MIN", "FACE_WIDTH_MIN",
                 "EYE_TILT_MAX_DEG", "NOSE_OFFSET_MAX", "SCORE_MIN"):
        check(f"Quality.{name} 已定义",
              isinstance(getattr(C.Quality, name), (int, float)),
              str(getattr(C.Quality, name)))
    check("亮度下限 < 上限", C.Quality.BRIGHT_MIN < C.Quality.BRIGHT_MAX)

    # ── ★ 回归守卫：阈值必须与「本机实测推导」在同一量级（2026-10-14 实战） ──
    #    bug 经过：config.py 里 SHARPNESS_MIN 一度硬编码 60（把设计方案里
    #    明确标注「这些是建议起点，不是硬门槛」的表格值当成了硬门槛），
    #    而本机实测清晰度中位仅 ~25（P10≈20）→ 门控把 96% 的帧全拒了，
    #    用户实机录入「一张都存不进去」。
    #    守则：清晰度/对比度是**软指标**，阈值必须落在实测分布的同一量级，
    #    不能是「理想值」或「通用建议值」。
    print("\n[回归守卫 · 软指标阈值不得虚高]")
    _sharp_med = 25.0      # 本机实测清晰度中位（两轮诊断 694 帧：25.4）
    _sharp_p10 = 20.0      # 本机实测 P10
    check("SHARPNESS_MIN 不得高于实测中位（否则门控形同虚设）",
          C.Quality.SHARPNESS_MIN <= _sharp_med,
          f"config={C.Quality.SHARPNESS_MIN} vs 实测中位={_sharp_med}")
    check("SHARPNESS_MIN 与 P10×0.8 推导值同量级（±8 以内）",
          abs(C.Quality.SHARPNESS_MIN - max(15.0, _sharp_p10 * 0.8)) < 8.0,
          f"config={C.Quality.SHARPNESS_MIN} vs 推导={max(15.0, _sharp_p10*0.8):.1f}")
    check("SHARPNESS_GOOD 仍保留为高标（仅供评级，非门槛）",
          C.Quality.SHARPNESS_GOOD >= 100.0,
          str(C.Quality.SHARPNESS_GOOD))
    _contrast_p10 = 23.6   # 本机实测对比度 P10
    check("CONTRAST_MIN 不得高于实测 P10 太多",
          C.Quality.CONTRAST_MIN <= _contrast_p10,
          f"config={C.Quality.CONTRAST_MIN} vs 实测 P10={_contrast_p10}")

    # ── ★ 回归守卫：摄像头打开 API 的两个致命坑（2026-10-14 实战） ──
    #    这两个坑曾导致「图片检测正常、摄像头永远打不开」，且 115 项自检全绿
    #    也没拦住 —— 因为旧测试全用 mock，从没真正触发 open_with_params。
    print("\n[回归守卫 · 摄像头打开 API]")

    # 1) params 里出现 Python float 必须抛异常 —— 这是真凶
    #    （2026-10-14 实测：VideoCapture(0, DSHOW, [int...]) 能开，
    #      但把值换成 float(...) 立刻抛 "Can't parse 'params' ... wrong type"）
    float_params_ctor_raises = False
    try:
        cv2.VideoCapture(0, cv2.CAP_DSHOW,
                         [cv2.CAP_PROP_FRAME_WIDTH, float(640),
                          cv2.CAP_PROP_FRAME_HEIGHT, float(480)])
    except cv2.error:
        float_params_ctor_raises = True
    check("构造函数 params 含 float → 抛错（真凶）", float_params_ctor_raises,
          "float 被当成属性 ID → 'Sequence item ... wrong type'")

    float_params_open_raises = False
    try:
        _c = cv2.VideoCapture()
        _c.open(0, cv2.CAP_DSHOW,
                [cv2.CAP_PROP_FRAME_WIDTH, float(640),
                 cv2.CAP_PROP_FRAME_HEIGHT, float(480)])
        _c.release()
    except cv2.error:
        float_params_open_raises = True
    check(".open() 里 params 含 float 同样抛错", float_params_open_raises)

    # 2) 对照：全 int 的 params 不该抛异常（证明 int 才是正确姿势）
    int_params_ok = True
    try:
        _c = cv2.VideoCapture()
        _c.open(0, cv2.CAP_DSHOW,
                [cv2.CAP_PROP_FRAME_WIDTH, 640, cv2.CAP_PROP_FRAME_HEIGHT, 480])
        _c.release()
    except cv2.error:
        int_params_ok = False
    check("全 int 的 params 不抛异常（对照）", int_params_ok)

    # 3) 我们自己的实现：open_with_params 必须用 .open() + 全 int
    #    用假 VideoCapture 拦截真实调用参数，验证姿势正确
    calls = {"ctor": [], "open": []}
    _real_vc = cv2.VideoCapture

    class _SpyCapture:
        """假 capture：记录构造与 open 的入参，且 isOpened 返回 False（不碰硬件）。"""
        def __init__(self, *a, **k):
            calls["ctor"].append((a, k))
        def open(self, *a, **k):
            calls["open"].append((a, k))
            return False
        def isOpened(self):
            return False
        def release(self):
            pass
        def get(self, _p):
            return 0.0
        def read(self):
            return False, None

    try:
        cv2.VideoCapture = _SpyCapture
        cam.open_with_params(0, 1280, 720, "MJPG")
    finally:
        cv2.VideoCapture = _real_vc

    check("构造时不带 params", all(len(a) <= 2 for a, _ in calls["ctor"]),
          f"ctor 入参个数: {[len(a) for a, _ in calls['ctor']]}")
    check("参数通过 .open() 传入（3 参）",
          bool(calls["open"]) and len(calls["open"][0][0]) == 3,
          f"open 入参个数: {[len(a) for a, _ in calls['open']]}")
    if calls["open"]:
        _params = calls["open"][0][0][2]
        check("★ params 全为 int（无 float）",
              all(isinstance(v, int) and not isinstance(v, bool) for v in _params),
              f"类型: {[type(v).__name__ for v in _params]}")
        check("params 为扁平偶数长度数组",
              len(_params) % 2 == 0 and len(_params) >= 4,
              f"len={len(_params)}")
        check("params 含 FRAME_WIDTH/HEIGHT",
              cv2.CAP_PROP_FRAME_WIDTH in _params and cv2.CAP_PROP_FRAME_HEIGHT in _params)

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
