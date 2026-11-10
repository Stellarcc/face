"""摄像头设备层 —— 后端选择、分辨率探测、坏帧防护。

设计依据：人脸识别系统_设计方案.md 3.3 节 / 问题记录 问题01

三个必须知道的坑（全部在这里解决）：
  1. Windows 默认后端（MSMF）静默忽略分辨率  → 优先 CAP_DSHOW
  2. 在已打开句柄上改分辨率会锁死驱动        → 分辨率只作构造参数传入
  3. 驱动可能静默降级                        → 必须读回验证
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# ============================================================
# 后端选择
# ============================================================
def _backend_flag(name: str) -> int:
    """把后端名映射到 OpenCV 常量。"""
    mapping = {
        "DSHOW": getattr(cv2, "CAP_DSHOW", 700),
        "MSMF": getattr(cv2, "CAP_MSMF", 1400),
        "ANY": cv2.CAP_ANY,
    }
    return mapping.get(name.upper(), cv2.CAP_ANY)


def backend_name(flag: int) -> str:
    for name in ("DSHOW", "MSMF"):
        if flag == _backend_flag(name):
            return name
    return "ANY"


def _fourcc(code: Optional[str]) -> int:
    if not code:
        return 0
    return cv2.VideoWriter_fourcc(*code)


# ============================================================
# 数据结构
# ============================================================
@dataclass
class OpenResult:
    """一次打开尝试的结果。"""

    width: int
    height: int
    fourcc: str
    backend: str
    ok: bool
    elapsed: float
    note: str = ""

    @property
    def resolution(self) -> str:
        return f"{self.width}×{self.height}"

    def __str__(self) -> str:
        mark = "✅" if self.ok else "⚠️ 降级"
        code = self.fourcc or "默认"
        return (
            f"{self.width}×{self.height:<5} {code:<5} {self.backend:<5} "
            f"{mark:<8} {self.elapsed:.2f}s {self.note}"
        )


@dataclass
class DeviceProfile:
    """设备档案 —— 出问题时能对比。"""

    index: int
    backend: str = ""
    width: int = 0
    height: int = 0
    fourcc: str = ""
    fps_reported: float = 0.0
    open_elapsed: float = 0.0
    attempts: list[OpenResult] = field(default_factory=list)

    @property
    def resolution(self) -> str:
        return f"{self.width}×{self.height}"

    @property
    def hw_limit(self) -> tuple[int, int]:
        """硬件上限 = 所有尝试中成功且最大的分辨率。"""
        best = (0, 0)
        for a in self.attempts:
            if a.ok and a.width * a.height > best[0] * best[1]:
                best = (a.width, a.height)
        if best == (0, 0):
            best = (self.width, self.height)
        return best

    def as_text(self) -> str:
        lines = [
            f"设备 index      : {self.index}",
            f"采集后端        : {self.backend}",
            f"实际分辨率      : {self.resolution}",
            f"编码格式        : {self.fourcc or '默认(YUYV)'}",
            f"设备报告帧率    : {self.fps_reported:.1f} FPS",
            f"打开耗时        : {self.open_elapsed:.2f} 秒",
            f"硬件上限        : {self.hw_limit[0]}×{self.hw_limit[1]}",
        ]
        return "\n".join(lines)


# ============================================================
# 打开（一次到位，参数随构造传入）
# ============================================================
def open_with_params(
    index: int,
    width: int,
    height: int,
    fourcc: Optional[str] = "MJPG",
    backend: str = "DSHOW",
    fps: int = 30,
    warmup: int = 0,
) -> tuple[Optional[cv2.VideoCapture], OpenResult]:
    """按构造参数打开摄像头，并读回验证。

    Returns:
        (cap, result) —— cap 为 None 表示打开失败。失败时调用方无需 release。
    """
    flag = _backend_flag(backend)
    # ★ 关键坑 2（2026-10-14 实机发现）：
    #   params 列表里**绝不能出现 Python float**。
    #   OpenCV 的 params 解析器把「非 int」的项当成「下一个属性 ID」，
    #   于是报 "Can't parse 'params'. Sequence item with index 1 has a wrong type"。
    #   必须全用 int：width / height / fps / fourcc 一律 int()。
    code = _fourcc(fourcc)
    params = [
        cv2.CAP_PROP_FRAME_WIDTH, int(width),
        cv2.CAP_PROP_FRAME_HEIGHT, int(height),
        cv2.CAP_PROP_FPS, int(fps),
    ]
    if code:
        params += [cv2.CAP_PROP_FOURCC, int(code)]

    t0 = time.time()
    try:
        # ★ 关键坑 1（2026-10-14 实机发现）：
        #   cv2.VideoCapture(idx, backend, params)  ← 构造函数只吃最多 2 个位置参数！
        #   会抛: "VideoCapture() takes at most 2 arguments (3 given)"
        #   正确姿势：先用无参构造，再用 .open(idx, backend, params) 传入参数列表。
        #   （`.open()` 才支持三参数重载；构造函数不支持 params。）
        #   已验证：cap.open(0, CAP_DSHOW, [W, 1280, H, 720, FOURCC, code])
        #           → 成功拿到 1280×720 MJPG。
        cap = cv2.VideoCapture()
        opened = cap.open(index, flag, params)
        if not opened and cap is not None:
            cap.release()
            cap = None
    except Exception as exc:                     # 某些后端会直接抛
        return None, OpenResult(width, height, fourcc or "", backend, False,
                                time.time() - t0, f"异常: {exc}")

    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        return None, OpenResult(width, height, fourcc or "", backend, False,
                                time.time() - t0, "打不开（被占用 / 不存在）")

    # 暖机：曝光与白平衡需要几帧才稳
    for _ in range(max(0, warmup)):
        cap.read()

    # ★ 读回验证 —— 驱动可能静默降级
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    elapsed = time.time() - t0

    ok = (actual_w, actual_h) == (width, height)
    note = "" if ok else "驱动降级"
    result = OpenResult(actual_w, actual_h, fourcc or "", backend, ok, elapsed, note)
    return cap, result


# ============================================================
# 日常打开：只试目标档，够用即停（速度优先）
# ============================================================
def open_best(
    index: int = 0,
    fast: bool = True,
) -> tuple[Optional[cv2.VideoCapture], DeviceProfile]:
    """打开摄像头，返回可用档位中最高的一档。

    fast=True  → 只试 FAST_CANDIDATES，实测约 0.8 秒（日常使用）
    fast=False → 试全部 CANDIDATES，产出完整档位记录（设备诊断）
    """
    from core import config as C

    cands = C.Camera.FAST_CANDIDATES if fast else C.Camera.CANDIDATES
    profile = DeviceProfile(index=index)
    tried: set[tuple[int, int]] = set()

    for width, height, fourcc in cands:
        # 同一分辨率只试一次编码组合，避免重复 open 拖慢
        key = (width, height)
        if key in tried and fast:
            continue
        tried.add(key)

        cap, res = open_with_params(
            index, width, height, fourcc,
            backend=C.Camera.PREFER_BACKEND,
            fps=C.Camera.TARGET_FPS,
            warmup=C.Camera.WARMUP_FRAMES,
        )
        profile.attempts.append(res)

        if cap is not None and res.ok:
            # 日常模式：拿到目标档就走
            if fast and res.width >= C.Camera.TARGET_WIDTH:
                profile.backend = res.backend
                profile.width, profile.height = res.width, res.height
                profile.fourcc = res.fourcc
                profile.open_elapsed = res.elapsed
                profile.fps_reported = cap.get(cv2.CAP_PROP_FPS)
                return cap, profile
            # 非 fast：继续试更高档，但保留当前作为兜底
            if not fast and res.width >= C.Camera.TARGET_WIDTH:
                profile.backend = res.backend
                profile.width, profile.height = res.width, res.height
                profile.fourcc = res.fourcc
                profile.open_elapsed = res.elapsed
                profile.fps_reported = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                continue
            if cap is not None:
                # 低分辨率但可用 —— 兜底保存
                if profile.width == 0:
                    profile.backend = res.backend
                    profile.width, profile.height = res.width, res.height
                    profile.fourcc = res.fourcc
                    profile.open_elapsed = res.elapsed
                    profile.fps_reported = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
        elif cap is not None:
            cap.release()

    # 没找到理想档 → 用最低档兜底再开一次
    if profile.width == 0:
        cap, res = open_with_params(
            index, 640, 480, None,
            backend=C.Camera.PREFER_BACKEND,
            warmup=C.Camera.WARMUP_FRAMES,
        )
        profile.attempts.append(res)
        if cap is not None:
            profile.backend = res.backend
            profile.width, profile.height = res.width, res.height
            profile.fourcc = res.fourcc
            profile.open_elapsed = res.elapsed
            profile.fps_reported = cap.get(cv2.CAP_PROP_FPS)
            return cap, profile

    return None, profile


# ============================================================
# 设备诊断：试完所有档位，产出完整记录
# ============================================================
def probe_and_open(index: int = 0) -> tuple[Optional[cv2.VideoCapture], DeviceProfile]:
    """逐个尝试候选档位，记录每一步结果（供设备体检报告使用）。"""
    return open_best(index, fast=False)


# ============================================================
# 坏帧防护
# ============================================================
def safe_read(cap: cv2.VideoCapture) -> Optional[np.ndarray]:
    """读一帧，任何异常都返回 None（不崩）。

    切换分辨率后 read() 可能抛:
        cv2.error: Assertion failed: _step >= minstep
    """
    if cap is None or not cap.isOpened():
        return None
    try:
        ok, frame = cap.read()
    except cv2.error:
        return None
    if not ok or frame is None or frame.size == 0:
        return None
    if frame.ndim != 3 or frame.shape[2] != 3:
        return None
    return frame


def measure_fps(cap: cv2.VideoCapture, seconds: float = 5.0) -> float:
    """固定时长计帧数，返回采集帧率。

    注意：这是采集帧率，不是处理帧率。两者要分开测。
    """
    if cap is None:
        return 0.0
    t0 = time.time()
    n = 0
    while time.time() - t0 < seconds:
        if safe_read(cap) is not None:
            n += 1
    dt = time.time() - t0
    return n / dt if dt > 0 else 0.0


def list_cameras(max_index: int = 5) -> list[int]:
    """探测哪些 index 能打开（Windows 上逐个试 DSHOW）。"""
    found = []
    for i in range(max_index):
        cap, _ = open_with_params(i, 640, 480, None, warmup=0)
        if cap is not None:
            found.append(i)
            cap.release()
    return found
