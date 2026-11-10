"""质量门控 G0~G5 —— 在入口把脏数据挡住。

设计依据：人脸识别系统_设计方案.md 4.4 节

顺序原则：亮度检查必须排在清晰度之前。
    低光下摄像头连锁三件事（提 ISO 增益 + 拉长曝光 + 强力降噪），
    结果清晰度必然趋近 0，但病因是「没光」。
    先报病因，用户才知道该去开灯，而不是去擦镜头。

核心原则：每一条拒绝理由，都必须对应到一个用户可执行的动作。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import face_metrics as metrics
from core import config as C


# ============================================================
# 结果
# ============================================================
@dataclass
class GateResult:
    ok: bool
    code: str = ""            # G0~G5 / PASS
    reason: str = ""          # 给用户看的中文原因
    action: str = ""          # 可执行动作
    metrics: dict = None

    @property
    def message(self) -> str:
        if self.ok:
            return "✅ 质量合格"
        return f"❌ {self.reason} → {self.action}"


# ============================================================
# 完整评估（返回详细结果）
# ============================================================
def evaluate(roi_bgr: np.ndarray,
             landmarks: np.ndarray | None = None,
             face_w: float = 0.0,
             score: float = 0.0) -> GateResult:
    """逐项检查 G0~G5，返回第一个不通过的原因。"""
    m = metrics.compute(roi_bgr, landmarks, face_w, score)
    md = m.to_dict()

    # ── G0 亮度（必须先查：它是清晰度低的上游原因）──────────
    if m.brightness < C.Quality.BRIGHT_MIN:
        return GateResult(False, "G0", "光照不足",
                          "请开灯，或转向有光源的方向", md)
    if m.brightness > C.Quality.BRIGHT_MAX:
        return GateResult(False, "G0", "画面过曝 / 强逆光",
                          "请背对光源，或换个位置", md)

    # ── G1 人脸框宽度 ────────────────────────────────────────
    if m.face_width < C.Quality.FACE_WIDTH_MIN:
        return GateResult(False, "G1", f"脸太小({m.face_width:.0f}px)",
                          "请靠近摄像头", md)

    # ── G2 清晰度（已在 112×112 归一化后计算）────────────────
    if m.sharpness < C.Quality.SHARPNESS_MIN:
        return GateResult(False, "G2", f"画面模糊(清晰度 {m.sharpness:.0f})",
                          "请稳住身体 / 擦净镜头 / 改善光照", md)

    # ── G3 左右眼连线倾角 ───────────────────────────────────
    if m.eye_tilt > C.Quality.EYE_TILT_MAX_DEG:
        return GateResult(False, "G3", f"检测到侧脸(倾角 {m.eye_tilt:.0f}°)",
                          "请正对摄像头", md)

    # ── G4 鼻子横向偏移 ─────────────────────────────────────
    if m.nose_offset > C.Quality.NOSE_OFFSET_MAX:
        return GateResult(False, "G4", "面部姿态异常",
                          "请把头摆正", md)

    # ── G5 检测置信度 ───────────────────────────────────────
    if m.score < C.Quality.SCORE_MIN:
        return GateResult(False, "G5", f"检测置信度不足({m.score:.2f})",
                          "请调整位置后重试", md)

    return GateResult(True, "PASS", "质量合格", "", md)


def check_gate(roi_bgr: np.ndarray, landmarks=None,
               face_w: float = 0.0, score: float = 0.0) -> tuple[bool, str]:
    """简化接口：返回 (是否通过, 原因文字)。"""
    r = evaluate(roi_bgr, landmarks, face_w, score)
    return r.ok, r.message


def evaluate_metrics(roi_bgr, landmarks, face_w: float, score: float) -> dict:
    """给绘制层用：返回 {ok, short, metrics}。

    short 是画在框旁边的极简标签（不超过 ~10 字）。
    注意：不用 emoji（PIL 默认字体不含，会显示方块）。
    """
    r = evaluate(roi_bgr, landmarks, face_w, score)
    if r.ok:
        return {"ok": True, "short": f"合格 {score:.2f}", "metrics": r.metrics}
    short = {
        "G0": "光照" if "不足" in r.reason else "过曝",
        "G1": "脸太小",
        "G2": "模糊",
        "G3": "侧脸",
        "G4": "姿态",
        "G5": "低置信",
    }.get(r.code, r.code)
    return {"ok": False, "short": f"!{short}", "metrics": r.metrics}


# ============================================================
# 亮度与清晰度分离（诊断提示）
# ============================================================
def diagnose_blur(brightness: float, sharpness: float) -> str:
    """区分「拍糊」和「没光」—— 两者处置完全不同。"""
    if brightness < C.Quality.BRIGHT_MIN:
        return "光照不足导致的画面黯淡（先开灯，不要擦镜头）"
    if brightness > C.Quality.BRIGHT_MAX:
        return "过曝导致细节丢失（请背对光源）"
    if sharpness < C.Quality.SHARPNESS_MIN:
        return "亮度正常但清晰度低 → 画面模糊，请稳住 / 擦净镜头"
    return "亮度与清晰度均正常"
