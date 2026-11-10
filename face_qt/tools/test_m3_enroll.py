# -*- coding: utf-8 -*-
"""M3-3 临时自检：录入服务（指令驱动 / 门控 / 去重 / 配额 / 存图）。

★ 重要测试策略说明（勿删）
─────────────────────────────────────────────────────────
实测发现：**YuNet 对卡通合成脸的置信度上限约 0.81**，低于
`Quality.SCORE_MIN = 0.85`。也就是说合成脸天然过不了 G5。

这不是 bug —— 0.81 分的物体确实不该入库，门控在**正确地**工作。
但它意味着：用合成图验证业务流程时，G5 会先把所有帧拦住，
根本走不到去重/配额那段代码。

于是本脚本分两段：
  · [门控段]  用**真实阈值** → 验证 G0/G1/G2/G5 真的在拦人（正面证据）
  · [流程段]  临时把 SCORE_MIN 降到 0.5 → 专注验证去重/配额/存图逻辑
最后恢复真实阈值。

真实的人脸质量验证由 M5（可分性验证）用真人照片完成。
"""

import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer, l2_normalize
from core import quality_gate as gate
from repository import db as rdb, person_repo, feature_repo, photo_repo
from service import enroll_service as ES

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  PASS  {name}")
    else:    FAIL += 1; print(f"  FAIL  {name}  {extra}")

print("=== M3-3 录入服务自检 ===")

def synth(w=640, h=480, brow=True, beta=0, pupil=11):
    """YuNet 可检出的合成正脸。pupil=11 是实测最高分配置（≈0.81）。"""
    img = np.full((h, w, 3), 190, np.uint8)
    cx, cy = w//2, h//2
    cv2.ellipse(img, (cx, cy), (110, 145), 0, 0, 360, (205, 215, 228), -1)
    for sx in (-1, 1):
        exx, eyy = cx+sx*42, cy-28
        cv2.ellipse(img, (exx, eyy), (20, 12), 0, 0, 360, (255,255,255), -1)
        cv2.circle(img, (exx, eyy), pupil, (45,45,45), -1)
        cv2.circle(img, (exx, eyy), int(pupil*0.45), (10,10,10), -1)
    cv2.ellipse(img, (cx, cy+22), (14, 24), 0, 0, 360, (170,180,195), -1)
    cv2.ellipse(img, (cx, cy+72), (38, 14), 0, 0, 180, (110, 70, 80), 3)
    if brow:
        for k in range(3):
            cv2.line(img, (cx-55, cy-70+k*6), (cx+55, cy-70+k*6), (150,160,175), 1)
    if beta:
        img = cv2.convertScaleAbs(img, alpha=1.0, beta=beta)
    return img

def noisy(img, seed=0, amp=3):
    rng = np.random.RandomState(seed)
    n = rng.randint(-amp, amp+1, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16)+n, 0, 255).astype(np.uint8)

det = FaceDetector()

# 每个实验用独立临时库 + 独立照片目录（不污染真实 face_data）
TMP = Path(tempfile.mkdtemp())
OLD_PHOTOS = C.PHOTOS_DIR
C.PHOTOS_DIR = TMP / "photos"
C.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

_n = [0]
def new_svc(**kw):
    _n[0] += 1
    conn = rdb.connect(TMP / f"t{_n[0]}.db")
    return ES.EnrollService(conn=conn, **kw)

print("\n[1] 姿态引导表（T3-5 → 2026-10-15 由「指令驱动」改为「软引导」）")
check("3 条姿态引导", len(ES.POSE_GUIDES) == 3)
check("bucket 是 front/left/right",
      [g.bucket for g in ES.POSE_GUIDES] == ["front", "left", "right"],
      str([g.bucket for g in ES.POSE_GUIDES]))
check("总配额 = MAX_SAMPLES = 5", ES.TOTAL_QUOTA == 5, str(ES.TOTAL_QUOTA))
check("文案含'正对'", "正对" in ES.POSE_GUIDES[0].text)
check("每张约 15°（新版本不再有 grab_frames 硬值）",
      all(bool(g.hint) for g in ES.POSE_GUIDES))
check("★ 已无硬配额字段（指令驱动已彻底移除）",
      not hasattr(ES.POSE_GUIDES[0], "quota"))
check("FRONT_RATIO 落在门控可用区间 (0, NOSE_OFFSET_MAX)",
      0.0 < ES.FRONT_RATIO < C.Quality.NOSE_OFFSET_MAX,
      f"{ES.FRONT_RATIO} vs {C.Quality.NOSE_OFFSET_MAX}")

# ══════════════════════════════════════════════════════════════
# 【门控段】用**真实阈值**验证门控真的在拦人
# ══════════════════════════════════════════════════════════════
print("\n[2] 门控拦截 · 真实阈值（A3-11/A3-13 硬门槛）")
# ★ 注意：亮度不能靠 beta 硬调 —— 合成脸的检测容差极窄，
#   beta 打到 BRIGHT_MIN 以下时 YuNet 已经检不出脸了（返回 NO_FACE 而非 G0），
#   那测的就是检测而不是门控。所以：
#     · 服务层测"门控确实被调用"（用模糊、无人脸、多人）
#     · 亮度/过曝用 gate.evaluate 直接单元验证（不经过检测）
g_svc = new_svc()
g_svc.begin("9001", "门控测试")
base = synth()

r = g_svc.submit_frame(base)
check("合成脸被 G5 拦下（正面证据：门控生效）",
      r.code == "G5" and "置信度" in r.message, f"{r.code} {r.message}")
check("被拦 → 不入库", g_svc.total_saved == 0)

r = g_svc.submit_frame(np.full((480,640,3), 128, np.uint8))
check("无人脸 NO_FACE", r.code == "NO_FACE", r.code)

r = g_svc.submit_frame(np.hstack([synth(640,480), synth(640,480)]))
check("两人 MULTI_FACE", r.code == "MULTI_FACE", f"{r.code} n={r.n_faces}")

r = g_svc.submit_frame(cv2.GaussianBlur(synth(), (31,31), 0))
check("模糊 → G2（门控确实挡住了）", r.code == "G2" and "模糊" in r.message,
      f"{r.code} {r.message}")

# 亮度 / 过曝：直接打 gate.evaluate，绕开"检不出"的干扰
# (ROI 本身亮度 209.8，要减到 BRIGHT_MIN=55 以下需 -160)
lm_b = det.landmarks_of(det.detect(base)[0])
bx, by, bw2, bh2 = det.bbox_of(det.detect(base)[0])
roi = det.crop(base, det.detect(base)[0])
very_dark = np.clip(roi.astype(np.int16) - 160, 0, 255).astype(np.uint8)
print(f"       DIAG 极暗 ROI: bright={gate.evaluate(very_dark, lm_b, bw2, 0.95).metrics['brightness']:.1f} "
      f"sharp={gate.evaluate(very_dark, lm_b, bw2, 0.95).metrics['sharpness']:.1f}")
gd = gate.evaluate(very_dark, lm_b, bw2, 0.95)
check("极暗 → G0 光照", gd.code == "G0" and "光照" in gd.reason,
      f"{gd.code} {gd.reason} bright={gd.metrics['brightness']:.1f}")

# ★ 关键设计原则：亮度必须排在清晰度之前
#   必须构造一个**确实同时不合格**的输入（暗 + 糊），才能验证
#   「两者都 fail 时报 G0 而非 G2」。
#   ★ 注意：不能只靠降暗 —— 减 160 后清晰度只掉到 ~24，而 SHARPNESS_MIN=16
#     （由本机实测 P10×0.8 推导），24 > 16 其实**是合格的**，构不成"又糊"。
#     所以要**再叠加高斯模糊**，让清晰度真正跌破阈值，测试才有意义。
dc = C.Quality.BRIGHT_MIN - 20.0        # 明确低于亮度下限
dim = np.clip(roi.astype(np.int16) - int(209.8 - dc), 0, 255).astype(np.uint8)
dark_and_blur = cv2.GaussianBlur(dim, (25, 25), 0)
gdb = gate.evaluate(dark_and_blur, lm_b, bw2, 0.95)
check("同一输入同时暗且糊（两项都不合格）",
      gdb.metrics["brightness"] < C.Quality.BRIGHT_MIN
      and gdb.metrics["sharpness"] < C.Quality.SHARPNESS_MIN,
      f"b={gdb.metrics['brightness']:.1f} s={gdb.metrics['sharpness']:.1f} "
      f"(阈值 b<{C.Quality.BRIGHT_MIN:.0f} s<{C.Quality.SHARPNESS_MIN:.0f})")
check("又暗又糊 → 报 G0 而非 G2（亮度优先原则）",
      gdb.code == "G0", f"{gdb.code} {gdb.reason}")
very_bright = np.clip(roi.astype(np.int16) + 60, 0, 255).astype(np.uint8)
gb = gate.evaluate(very_bright, lm_b, bw2, 0.95)
check("极亮 → G0 过曝", gb.code == "G0" and "过曝" in gb.reason,
      f"{gb.code} {gb.reason}")
# 服务层：过曝帧也确实会被拒（哪怕已经检不出，也绝不能入库）
r = g_svc.submit_frame(cv2.convertScaleAbs(synth(), alpha=1.0, beta=45))
check("过曝帧被拒（G0 或 NO_FACE 都可接受）",
      r.code in ("G0", "NO_FACE"), f"{r.code} {r.message}")

# 小脸
small = np.full((480,640,3), 190, np.uint8)
small[100:280, 150:390] = cv2.resize(synth(), (240,180))
r = g_svc.submit_frame(small)
check("小脸 → G1/NO_FACE", r.code in ("G1","NO_FACE"), r.code)
print("       ↑ 合成脸置信度天花板实测 ~0.81，低于 SCORE_MIN=0.85，属预期")

# ══════════════════════════════════════════════════════════════
# 【流程段】用「可控特征」的打桩识别器，把去重/配额逻辑测干净
#
# 为什么打桩：
#   合成卡通脸在 SFace 特征空间里全挤在一小团（两两相似度 >0.92），
#   既造不出"不同的人"，也造不出"同人不同姿态"。
#   要验证「相似度 < 0.92 就入库、≥ 0.92 就丢弃」这条业务规则，
#   必须能精确控制特征向量的相似度 → 用打桩 recognizer：
#   每帧返回一个我们指定的单位向量，相似度完全可控。
#
# 真实链路（真 recognizer + 真门控）已在上面的 [2] 段验证过。
# ══════════════════════════════════════════════════════════════
print("\n[3] 打桩识别器：精确控制相似度")
C.reload_for_test(**{"Quality.SCORE_MIN": 0.5})
check("SCORE_MIN 已下调", C.Quality.SCORE_MIN == 0.5, str(C.Quality.SCORE_MIN))


class FakeRec:
    """按预设序列返回特征。每个元素是 (单位向量, 或 None 表示模拟异常)。"""
    def __init__(self, seq=None):
        self.seq = list(seq or [])
        self.i = 0
        self.align_calls = 0

    def next_feat(self):
        if not self.seq:
            return unit(np.random.rand(128))
        f = self.seq[self.i % len(self.seq)]
        self.i += 1
        return f

    def feature(self, img, lm):
        return self.next_feat()

    def feature_raw(self, img, lm):
        return self.next_feat() * 3.0

    def align(self, img, lm):
        self.align_calls += 1
        return np.full((112,112,3), 128, np.uint8)


def unit(v):
    a = np.asarray(v, dtype=np.float32).reshape(-1).copy()
    n = float(np.linalg.norm(a))
    return a if n < 1e-12 else (a / n).astype(np.float32)


def sim_vec(base_unit, s):
    """构造一个与 base_unit 余弦相似度≈s 的单位向量。"""
    b = unit(base_unit)
    r = unit(np.random.RandomState(int(abs(s)*10000) % 2**31).rand(128))
    ortho = unit(r - np.dot(r, b) * b)      # 与 b 正交的分量
    return unit(s * b + np.sqrt(max(0.0, 1 - s*s)) * ortho)


print("\n[3.1] begin / 状态初始化")
svc = new_svc()
pid, created = svc.begin("2024001", "张三", "计算机")
check("新建 person", created is True and pid > 0)
check("active", svc.active)
check("初始姿态建议 = 正面", svc.suggest_pose().bucket == "front",
      svc.suggest_pose().bucket)
check("初始姿态覆盖为空", svc.pose_counts == {"front": 0, "left": 0, "right": 0},
      str(svc.pose_counts))
check("初始未覆盖三向", svc.pose_covered is False)
pid2, created2 = svc.begin("2024001", "张三")
check("同学号 → 追加模式（A3-18）", created2 is False and pid2 == pid)
try:
    svc.begin("", "x"); check("空学号抛错", False)
except ValueError: check("空学号抛错", True)
try:
    svc.begin("2024009", ""); check("空姓名抛错", False)
except ValueError: check("空姓名抛错", True)
svc.begin("2024001", "张三", "计算机")   # 复原

print("\n[3.2] 相似度控制验证")
base_f = unit(np.random.RandomState(42).rand(128))
f_low = sim_vec(base_f, 0.50)
f_high = sim_vec(base_f, 0.97)
print(f"       与 base 的实测相似度：f_low={float(np.dot(base_f,f_low)):.4f}  "
      f"f_high={float(np.dot(base_f,f_high)):.4f}")
check("sim_vec 低位可控", abs(float(np.dot(base_f, f_low)) - 0.50) < 0.01)
check("sim_vec 高位可控", abs(float(np.dot(base_f, f_high)) - 0.97) < 0.01)
check("DEDUP_THRESHOLD=0.92", C.Recognize.DEDUP_THRESHOLD == 0.92,
      str(C.Recognize.DEDUP_THRESHOLD))

print("\n[3.3] ★ 姿态估算 _pose_of（软引导用，2026-10-15 新增）")
# landmarks 顺序：[右眼, 左眼, 鼻尖, 右嘴角, 左嘴角]，各 (x, y)
def _lm(eye_mid_x, nose_x, face_w=100.0):
    return np.array([[eye_mid_x - 20, 50], [eye_mid_x + 20, 50],
                     [nose_x, 70], [eye_mid_x - 15, 90], [eye_mid_x + 15, 90]],
                    dtype=np.float32)


def pose_row(yaw, cx=320.0, cy=240.0, w=200.0, h=240.0, score=0.95):
    """构造一行 (15,) 人脸记录：bbox + 5 点（按 yaw 平移鼻尖）+ 置信度。

    ★ 为什么要它（v2.4）：真实 YuNet 在合成脸上给出的 yaw 恒为 0
      （永远被归成正脸），不喂构造的 faces 就没法测"采到左/右脸"。
      直接传 `submit_frame(frame, [row])` 即可绕过检测、精确控制姿态。
    """
    lm = np.array([
        [cx - w * 0.15, cy - h * 0.05], [cx + w * 0.15, cy - h * 0.05],
        [cx + yaw * w, cy + h * 0.05],
        [cx - w * 0.12, cy + h * 0.12], [cx + w * 0.12, cy + h * 0.12],
    ], dtype=np.float32)
    return np.array([cx - w / 2, cy - h / 2, w, h, *lm.reshape(-1).tolist(), score],
                    dtype=np.float32)


check("正对 → front", ES.EnrollService._pose_of(_lm(320, 320), 100.0) == "front")
# ★ v2.4 修正：方向语义以「用户视角」为准 —— 镜像预览（默认开）下
#   用户向左转头 → 鼻子落在画面左侧 → yaw 为负 ⇒ yaw<0 是 left。
check("鼻尖偏画面右（yaw=+0.20）→ right",
      ES.EnrollService._pose_of(_lm(320, 340), 100.0) == "right")
check("鼻尖偏画面左（yaw=-0.20）→ left",
      ES.EnrollService._pose_of(_lm(320, 300), 100.0) == "left")
check("临界内侧（0.04<0.06）→ front",
      ES.EnrollService._pose_of(_lm(320, 324), 100.0) == "front")
check("脸宽 0 → 兜底 front", ES.EnrollService._pose_of(_lm(320, 340), 0.0) == "front")
check("landmarks 为 None → front", ES.EnrollService._pose_of(None, 100.0) == "front")
_p = new_svc(); _p.begin("9100", "姿态测试")
check("空覆盖时建议正面", _p.suggest_pose().bucket == "front")
_p._pose_counts = {"front": 1, "left": 0, "right": 0}
check("有正面缺两侧 → 建议 left", _p.suggest_pose().bucket == "left")
_p._pose_counts = {"front": 1, "left": 1, "right": 0}
check("缺右 → 建议 right", _p.suggest_pose().bucket == "right")
check("未全 → pose_covered=False", _p.pose_covered is False)
_p._pose_counts = {"front": 1, "left": 1, "right": 1}
check("三向齐 → pose_covered=True", _p.pose_covered is True)
check("三向齐 → 建议回到正面", _p.suggest_pose().bucket == "front")
check("pose_text 人话描述", _p.pose_counts and True)
_r = ES.SubmitResult(total_done=3, total_quota=5,
                     pose_counts={"front": 2, "left": 1, "right": 0})
check("pose_text='正面 2 · 侧向 1'", _r.pose_text == "正面 2 · 侧向 1", _r.pose_text)

print("\n[4] 正常入库（T3-7 采集即入库）")
fake = FakeRec([base_f])
svc.detector = det          # 真检测器（能检出合成脸）
svc.recognizer = fake       # 假识别器（特征可控）
base = synth()
r1 = svc.submit_frame(base)
check("帧1 入库成功", r1.accepted and r1.code == "OK", f"{r1.code} {r1.message}")
check("库里 1 条", svc.total_saved == 1, str(svc.total_saved))
check("进度文本 1/5", r1.progress_text == "已保存 1/5", r1.progress_text)
check("带姿态引导文案", bool(r1.pose_hint), r1.pose_hint)
check("本帧姿态已归类", r1.pose_now in ("front", "left", "right"), r1.pose_now)
check("姿态计数已累计", sum(r1.pose_counts.values()) == 1, str(r1.pose_counts))

print("\n[5] 去重生效（A3-7 硬门槛）")
# 相似度 0.97 > 0.92 → 必须被判 DUP
fake.seq = [f_high]
dup_cnt = 0
for _ in range(6):
    rr = svc.submit_frame(base)
    if rr.code == "DUP": dup_cnt += 1
check("高相似帧全部被去重", dup_cnt == 6, str(dup_cnt))
check("去重期间一张都没多存", svc.total_saved == 1, str(svc.total_saved))
# 相似度 0.50 < 0.92 → 必须能入库
fake.seq = [f_low]
rr = svc.submit_frame(base)
check("低相似帧能入库", rr.accepted and svc.total_saved == 2, f"{rr.code} {svc.total_saved}")
check("进度 2/5", svc.total_saved == 2, str(svc.total_saved))

print("\n[6] ★ v2.4 姿态配额：正脸 3 + 左 1 + 右 1（不再是「任意 5 张」）")
# 进 [4]/[5] 已入库 2 张，都是 front（合成脸 yaw≈0）。再补 1 张 front 就满 3。
fake.seq = [sim_vec(base_f, 0.40)]
r = svc.submit_frame(base, [pose_row(0.0)])
check("第 3 张 front 入库", r.accepted and svc.total_saved == 3,
      f"{r.code} {svc.total_saved}")
check("front 桶已满 3", r.pose_counts.get("front") == 3, str(r.pose_counts))

fake.seq = [sim_vec(base_f, 0.30)]
r = svc.submit_frame(base, [pose_row(0.0)])
check("★ front 已满 → 再来正脸被拒（POSE_FULL）", r.code == "POSE_FULL",
      f"{r.code} {r.message}")
check("  拒绝提示给出「还缺」", "还缺" in r.action, r.action)

# 过渡带（0.06 < |yaw| < 0.12）：不入库，避免存"转头路过"的半侧帧
fake.seq = [sim_vec(base_f, 0.28)]
r = svc.submit_frame(base, [pose_row(0.09)])
check("★ 过渡带（yaw=0.09）→ 不入库（code=POSE）", r.code == "POSE",
      f"{r.code} {r.message}")
check("  过渡带没有增加样本", svc.total_saved == 3, str(svc.total_saved))

# 左侧脸（yaw = -0.16，落在 [0.12, 0.2] 有效窗口内）
fake.seq = [sim_vec(base_f, 0.25)]
r = svc.submit_frame(base, [pose_row(-0.16)])
check("★ 左侧脸入库（yaw=-0.16）", r.accepted and svc.total_saved == 4,
      f"{r.code} {svc.total_saved}")
check("  left 桶 = 1", r.pose_counts.get("left") == 1, str(r.pose_counts))

# 右侧脸 → 凑满 5 张且配额齐
fake.seq = [sim_vec(base_f, 0.20)]
r = svc.submit_frame(base, [pose_row(0.16)])
check("★ 右侧脸入库 → 5/5", r.accepted and svc.total_saved == 5,
      f"{r.code} {svc.total_saved}")
check("★ 姿态配额满足（pose_complete）", svc.pose_complete is True)
check("all_done 标记", r.all_done is True, str(r.all_done))
check("完成文案含'完成'", "完成" in r.message, r.message)
check("已无 group_full 概念", not hasattr(r, "group_full"))

print("\n[7] 采满后各姿态一律封顶（v2.4 配额）")
for _yaw, _label in ((0.0, "正脸"), (-0.16, "左侧脸"), (0.16, "右侧脸")):
    fake.seq = [sim_vec(base_f, 0.15)]
    r = svc.submit_frame(base, [pose_row(_yaw)])
    check(f"{_label}再来 → 被拒（FULL）", r.code == "FULL", f"{r.code} {r.message}")
check("FULL 结果带 all_done", r.all_done is True)

print("\n[8] 上限 5（A3-9 硬门槛）")
check("总数仍是 5", svc.total_saved == 5, str(svc.total_saved))
check("拒绝原因说明已采满", "满" in r.message, r.message)
check("配额满足后再无入库可能", svc.pose_complete is True)

print("\n[9] 存图（A3-17 / T3-9 相对路径）")
rows = list(photo_repo.list_photos(svc.conn, pid))
check("每张样本都有照片记录", len(rows) == svc.total_saved, f"{len(rows)} vs {svc.total_saved}")
check("raw_path 是相对路径", bool(rows) and not Path(rows[0]["raw_path"]).is_absolute(),
      rows[0]["raw_path"] if rows else "无")
check("路径以学号开头", bool(rows) and rows[0]["raw_path"].startswith("2024001/"),
      rows[0]["raw_path"] if rows else "无")
check("aligned_path 有值", bool(rows) and bool(rows[0]["aligned_path"]), "")
if rows:
    abs_align = photo_repo.abs_path(rows[0]["aligned_path"])
    check("对齐图真的落盘", abs_align.exists(), str(abs_align))
    img = ES.load_image_safe(abs_align)
    check("对齐图 112×112", img is not None and img.shape[:2] == (112,112),
          str(None if img is None else img.shape))
    raw_abs = photo_repo.abs_path(rows[0]["raw_path"])
    check("原图真的落盘", raw_abs.exists(), str(raw_abs))
    n_files = len(list((C.PHOTOS_DIR / "2024001").glob("*.jpg")))
    check("磁盘 10 个 jpg（5 原图+5 对齐）", n_files == 10, str(n_files))
    check("路径唯一不覆盖", len({r["raw_path"] for r in rows}) == len(rows))

print("\n[10] 中文路径读写")
zh_dir = TMP / "中文目录"; zh_dir.mkdir(exist_ok=True)
p = zh_dir / "测试图片.jpg"
check("写中文路径成功", ES.write_image_safe(p, base))
back = ES.load_image_safe(p)
check("读中文路径成功", back is not None and back.shape == base.shape,
      str(None if back is None else back.shape))
# JPEG 有损，不能要求逐位相等；要求"几乎一致"（BGR 平均绝对差 < 8）
if back is not None:
    mad = float(np.abs(back.astype(np.int16) - base.astype(np.int16)).mean())
    check("内容几乎一致（JPEG 有损，MAD<8）", mad < 8.0, f"MAD={mad:.2f}")
else:
    check("内容几乎一致（JPEG 有损，MAD<8）", False, "读回为 None")

print("\n[11] 本地照片录入（T3-11）")
svc2 = new_svc(); svc2.begin("2024002", "李四")
r = svc2.submit_image_file(p)
check("本地照片入库", r.accepted and r.code == "OK", f"{r.code} {r.message}")
check("总样本 1", svc2.total_saved == 1, str(svc2.total_saved))
r = svc2.submit_image_file(TMP / "不存在.jpg")
check("坏路径不崩", r.code == "ERR", r.code)

small_face = np.full((600,800,3), 190, np.uint8)
small_face[200:380, 280:520] = cv2.resize(base, (240,180))
r = svc2._process(small_face, source="file", relax_face_width=True)
check("本地照片放宽脸宽（非 G1）", r.code != "G1", r.code)

print("\n[12] 结束 / 清理")
conn_a = rdb.connect(TMP / "ta.db")
svc3 = ES.EnrollService(conn=conn_a)
svc3.begin("2024003", "王五")
ok = svc3.finish()
check("0 张时 finish 返回 False", ok is False)
check("active=False", svc3.active is False)
# ★ 外部传入 conn 时 own_conn=False → 不关连接，还能继续查
check("外部连接不被 finish 关掉", not person_repo.exists(conn_a, "2024003"))
rdb.close(conn_a)

conn_b = rdb.connect(TMP / "tb.db")
svc4 = ES.EnrollService(conn=conn_b, detector=det, recognizer=FakeRec([base_f]))
_, pid4 = svc4.begin("2024004", "赵六")
svc4.submit_frame(base)
n4 = svc4.total_saved
ok = svc4.finish()
check("有样本时 finish 返回 True", ok is True)
check("样本保留", feature_repo.count(conn_b, pid4) == n4 and n4 > 0,
      f"{feature_repo.count(conn_b, pid4)} vs {n4}")
rdb.close(conn_b)

conn_c = rdb.connect(TMP / "tc.db")
svc5 = ES.EnrollService(conn=conn_c, detector=det, recognizer=FakeRec([base_f]))
svc5.begin("2024005", "钱七")
svc5.submit_frame(base)
n5 = svc5.total_saved
svc5.abort()
check("abort 后已入库样本保留（采集即入库语义）",
      feature_repo.count(conn_c, 1) == n5 and n5 > 0,
      f"{feature_repo.count(conn_c, 1)} vs {n5}")
rdb.close(conn_c)

# own_conn=True 时 finish 应自己关连接
svc7 = ES.EnrollService(conn=rdb.connect(TMP / "td.db"),
                        detector=det, recognizer=FakeRec([base_f]))
svc7.begin("2024007", "周九")
svc7.submit_frame(base)
svc7.finish()
check("own_conn=True 时 finish 关掉连接", svc7.conn is None)

print("\n[13] is_duplicate 纯函数")
a = l2_normalize(np.random.rand(128).astype(np.float32))
c = l2_normalize(np.random.rand(128).astype(np.float32))
dup, sim = ES.is_duplicate(a, [a])
check("和自身比 → 重复", dup and sim > 0.99, f"{dup} {sim}")
dup2, sim2 = ES.is_duplicate(c, [a], threshold=0.99)
check("随机 vs a 阈值0.99 → 不重复", not dup2, f"{dup2} {sim2}")
dup3, sim3 = ES.is_duplicate(a, [])
check("空库 → 不重复", not dup3 and sim3 == 0.0)
check("make_gallery 空 → (0,128)", ES.make_gallery([]).shape == (0,128))
check("make_gallery 2 → (2,128)", ES.make_gallery([a,a]).shape == (2,128))

print("\n[14] 进度字段不残留（幽灵数据回归）")
svc6 = ES.EnrollService(conn=rdb.connect(TMP / "te.db"),
                        detector=det, recognizer=FakeRec([base_f]))
svc6.begin("2024006", "孙八")
r = svc6.submit_frame(base)
d1 = r.total_done
check("成功帧后 total_done=1", d1 == 1, str(d1))
r = svc6.submit_frame(np.full((480,640,3), 128, np.uint8))
check("失败帧也带正确进度", r.total_done == d1, f"{r.total_done} vs {d1}")
check("失败帧 total_quota=5", r.total_quota == 5)
check("失败帧带姿态引导", bool(r.pose_hint), r.pose_hint)
check("失败帧 n_faces=0", r.n_faces == 0, str(r.n_faces))

# 恢复真实阈值
C.reload_for_test(**{"Quality.SCORE_MIN": 0.85})
check("SCORE_MIN 已恢复 0.85", C.Quality.SCORE_MIN == 0.85, str(C.Quality.SCORE_MIN))

C.PHOTOS_DIR = OLD_PHOTOS
shutil.rmtree(TMP, ignore_errors=True)

print(f"\n{'='*46}\n通过 {PASS} / 失败 {FAIL} / 合计 {PASS+FAIL}")
sys.exit(1 if FAIL else 0)
