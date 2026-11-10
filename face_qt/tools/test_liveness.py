"""活体检测自检（core/liveness.py + attend_service 集成）。

设计依据：core/liveness.py 模块 docstring、config.Liveness。

★ 为什么不需要真人视频：
    活体状态机只吃「5 个关键点坐标」，不吃图像。所以用**构造的关键点序列**
    就能把状态机测穿 —— 与 M3/M4 用打桩 recognizer 测门控是同一套思路。
    真正需要真人验证的只有「MOUTH_DELTA / YAW_THRESHOLD 灵不灵」，
    那交给真机脚本 tools/diagnose_liveness.py。

★ v2.2（2026-10-16）新增第 [8] 节「反照片集加固」——起因是用户实测
  「相册里各存一张 正脸/张嘴/左转/右转，提示哪个换哪张」竟能通过。

注意：本文件用**临时数据库**，不碰用户的 face_data/attendance.db。
"""
import math
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from core.liveness import (
    ACTION_LEFT, ACTION_MOUTH, ACTION_POOL, ACTION_RIGHT,
    LivenessSession, eye_roll_deg, mouth_open_ratio, signed_yaw,
)
from repository import db as rdb, feature_repo, person_repo
from service.attend_service import AttendService

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


# ================================================================
# 构造关键点（5 点：右眼/左眼/鼻尖/右嘴角/左嘴角）
# ================================================================
W, H = 200.0, 240.0


def lm_of(cx=320.0, cy=240.0, w=W, h=H, yaw=0.0, mouth=0.0, roll=0.0):
    """按 yaw / mouth / roll 参数生成 (5,2) 关键点。

    signed_yaw  = (nose_x - eye_mid_x)/w = yaw          （恒等映射，便于断言）
    mouth_open  = (mouth_mid_y - nose_y)/h = 0.28+mouth （同上）
    eye_roll    = roll（度）—— 用左右眼 y 差制造倾角
    """
    eye_dx = w * 0.15
    eye_x0, eye_x1 = cx - eye_dx, cx + eye_dx
    eye_y0 = cy - h * 0.05
    eye_y1 = eye_y0 + (2 * eye_dx) * math.tan(math.radians(roll))
    nose_y = cy + h * 0.05
    mouth_y = nose_y + (0.28 + mouth) * h
    return np.array([
        [eye_x0, eye_y0],            # 右眼
        [eye_x1, eye_y1],            # 左眼
        [cx + yaw * w, nose_y],      # 鼻尖（yaw 直接搬横向偏移）
        [cx - w * 0.12, mouth_y],    # 右嘴角
        [cx + w * 0.12, mouth_y],    # 左嘴角
    ], np.float32)


def force_action(sess, action):
    """把会话固定成某个动作（确定性测试用）。"""
    sess._actions = [action]
    sess._idx = 0
    sess._passed = False
    sess._hold = 0
    sess._rest_seen = False
    sess._prev_yaw = sess._prev_mouth = None
    sess._mouth_floor = float("inf")


def smooth_seq(sess, action, roll=0.0, target=None):
    """**平滑**把动作做到位（每帧步长 ≤ config 上限），返回最后一帧状态。

    必须平滑：v2.2 把单帧突变判为「画面硬切（换照片）」，直接喂目标值会被拒。
    """
    if target is None:
        target = 0.16 if action == ACTION_MOUTH else 0.30
    st = sess.state
    if action == ACTION_MOUTH:
        m = 0.0
        while m < target - 1e-9:
            m = min(target, m + C.Liveness.MAX_MOUTH_STEP * 0.5)
            st = sess.update(lm_of(mouth=m, roll=roll), W, H)
    else:
        sign = -1.0 if action == ACTION_LEFT else 1.0
        y = 0.0
        while abs(y) < target - 1e-9:
            y += sign * (C.Liveness.MAX_YAW_STEP * 0.5)
            if abs(y) > target:
                y = sign * target
            st = sess.update(lm_of(yaw=y, roll=roll), W, H)
    return st


def complete_action(sess, safety=40):
    """从中性起点平滑做完当前动作并保持到达成（自动适配 left/right/mouth）。"""
    act = sess.current_action
    idx0 = sess._idx
    sess.update(lm_of(), W, H)                     # 中性起点（建立 rest + 基线）
    smooth_seq(sess, act)
    tgt = (lm_of(mouth=0.16) if act == ACTION_MOUTH
           else lm_of(yaw=(-0.30 if act == ACTION_LEFT else 0.30)))
    for _ in range(safety):
        if sess.passed or sess._idx != idx0:
            break
        sess.update(tgt, W, H)
    return sess.state


print("=== 活体检测自检（core/liveness.py + attend_service 集成）===")


# ---------------------------------------------------------------- [1] 几何量
print("\n[1] 几何量（带符号 yaw / 张嘴比 / 眼倾角）")
check("yaw 正号", abs(signed_yaw(lm_of(yaw=0.3), W) - 0.3) < 1e-5,
      str(signed_yaw(lm_of(yaw=0.3), W)))
check("yaw 负号", abs(signed_yaw(lm_of(yaw=-0.3), W) + 0.3) < 1e-5,
      str(signed_yaw(lm_of(yaw=-0.3), W)))
check("yaw 正对≈0", abs(signed_yaw(lm_of(yaw=0.0), W)) < 1e-6)
check("张嘴比基线 0.28", abs(mouth_open_ratio(lm_of(mouth=0.0), H) - 0.28) < 1e-5,
      str(mouth_open_ratio(lm_of(mouth=0.0), H)))
check("张嘴比 +0.1", abs(mouth_open_ratio(lm_of(mouth=0.1), H) - 0.38) < 1e-5,
      str(mouth_open_ratio(lm_of(mouth=0.1), H)))
check("眼倾角 0°（正脸）", eye_roll_deg(lm_of(roll=0.0)) < 1e-6)
check("眼倾角 30°（旋转照片）", abs(eye_roll_deg(lm_of(roll=30.0)) - 30.0) < 0.5,
      str(eye_roll_deg(lm_of(roll=30.0))))
check("脸宽非法 → 0", signed_yaw(lm_of(), 0.0) == 0.0)


# ---------------------------------------------------------------- [2] 静止不通过
print("\n[2] 静止不动（照片场景）→ 永远不通过")
sess = LivenessSession(n_actions=1, rng=random.Random(1))
for _ in range(30):
    st = sess.update(lm_of(yaw=0.0), W, H)
check("30 帧静止 → 未通过", not st.passed)
check("仍有待完成动作", sess.current_action in ACTION_POOL, sess.current_action)
check("进度为 0", st.progress == 0.0, str(st.progress))
check("提示含动作", "转" in st.hint or "嘴" in st.hint, st.hint)


# ---------------------------------------------------------------- [3] 保持帧数
print("\n[3] 动作需连续保持 HOLD_FRAMES 帧（防抖 / 防一帧噪声）")
sesa = LivenessSession(n_actions=1, rng=random.Random(2))
force_action(sesa, ACTION_LEFT)
for _ in range(3):
    sesa.update(lm_of(), W, H)                      # 中性
for y in (-0.06, -0.12, -0.18, -0.18):              # 达标仅 2 帧
    st = sesa.update(lm_of(yaw=y), W, H)
check("达标未满 HOLD_FRAMES → 未通过", not st.passed, str(st.passed))
st = sesa.update(lm_of(yaw=-0.06), W, H)            # 松回来 → 断开保持
check("中途松手 → 保持清零（仍未通过）", not st.passed)
for y in (-0.12, -0.18, -0.18, -0.18):              # 重新连续达标 3 帧
    st = sesa.update(lm_of(yaw=y), W, H)
check("连续保持 HOLD_FRAMES → 通过", st.passed, str(st.passed))


# ---------------------------------------------------------------- [4] 随机 & reset
print("\n[4] 随机出题 & reset")
acts_seen = set()
for _ in range(60):
    s = LivenessSession(n_actions=1, rng=random.Random(random.random()))
    acts_seen.add(s.current_action)
check("随机动作都在池内", acts_seen <= set(ACTION_POOL), str(acts_seen))
check("动作池被覆盖到 ≥2 种", len(acts_seen) >= 2, str(acts_seen))

sess4 = LivenessSession(n_actions=1, rng=random.Random(7))
sess4.reset()
check("reset 后未通过", not sess4.passed)
check("reset 后仍有待完成动作", sess4.current_action in ACTION_POOL)
check("N_ACTIONS 生效", len(sess4.actions) == max(1, C.Liveness.N_ACTIONS),
      str(sess4.actions))
check("reset 清空了「中性已见」标记", sess4._rest_seen is False)


# ---------------------------------------------------------------- [5] 组合动作
print("\n[5] 组合动作（N_ACTIONS=2）：全部完成才通过")
sess5 = LivenessSession(n_actions=2, rng=random.Random(5))
check("抽到 2 个动作", len(sess5.actions) == 2, str(sess5.actions))
first = sess5.actions[0]
complete_action(sess5)
check("只完成第 1 个 → 未通过", not sess5.passed)
check("已推进到第 2 个动作", sess5.current_action == sess5.actions[1],
      f"{sess5.current_action} vs {sess5.actions[1]}")
st = complete_action(sess5)
check("完成第 2 个 → 通过", st.passed)
check("通过后提示含「通过」", "通过" in st.hint, st.hint)


# ---------------------------------------------------------------- [6] 超时换题
print("\n[6] 动作超时 → 重新随机（不硬失败）")
C.reload_for_test(**{"Liveness.TIMEOUT_SEC": 0.2})   # timeout_frames=5
sess6 = LivenessSession(n_actions=1, rng=random.Random(9))
for _ in range(8):
    st6 = sess6.update(lm_of(), W, H)
check("超时后给出换题提示", "超时" in st6.reason, st6.reason)
check("超时后仍未通过", not st6.passed)
C.reload_for_test(**{"Liveness.TIMEOUT_SEC": 10.0})  # 还原


# ---------------------------------------------------------------- [7] 通过 TTL
print("\n[7] 通过后有效期（PASS_TTL）—— 堵「做完动作换人顶包」")
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 0.1})   # ttl_frames=2
sess7 = LivenessSession(n_actions=1, rng=random.Random(11))
complete_action(sess7)
check("先通过", sess7.passed)
for _ in range(5):
    st7 = sess7.update(lm_of(), W, H)
check("超过 TTL 自动重新出题", not sess7.passed, str(sess7.passed))
check("TTL 提示含「超时」", "超时" in st7.reason, st7.reason)
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 6.0})  # 还原


# ---------------------------------------------------------------- [8] ★ 反照片集
print("\n[8] ★ v2.2 反照片集加固（本次用户实测漏洞）")

# 8.1 首帧即达成：一上来就给「已转头」的照片
s81 = LivenessSession(n_actions=1, rng=random.Random(21))
force_action(s81, ACTION_LEFT)
for _ in range(10):
    st81 = s81.update(lm_of(yaw=-0.30), W, H)       # 一开始就是转头姿态
check("★ 首帧即达成（直接给已转头照片）→ 不通过", not st81.passed)
check("  未观察到中性姿态（_rest_seen=False）", s81._rest_seen is False)

# 8.2 硬切：先正脸，再一帧之内换成做好的动作照片
s82 = LivenessSession(n_actions=1, rng=random.Random(22))
force_action(s82, ACTION_LEFT)
for _ in range(2):
    s82.update(lm_of(), W, H)                        # 正脸（拿到 rest）
st82 = s82.update(lm_of(yaw=-0.30), W, H)            # ★ 一帧跳 0→-0.30
check("★ 单帧硬切（换照片）→ 判为跳变", "跳变" in st82.reason, st82.reason)
for _ in range(6):
    st82 = s82.update(lm_of(yaw=-0.30), W, H)        # 一直举着动作照片
check("★ 硬切后持续举照片 → 仍不通过", not st82.passed)

# 8.3 旋转照片：用 roll 伪造 yaw（平滑，不触发硬切）
s83 = LivenessSession(n_actions=1, rng=random.Random(23))
force_action(s83, ACTION_LEFT)
for _ in range(2):
    s83.update(lm_of(), W, H)
smooth_seq(s83, ACTION_LEFT, roll=30.0)              # 平滑但 roll=30°
for _ in range(10):
    st83 = s83.update(lm_of(yaw=-0.30, roll=30.0), W, H)
check("★ 旋转照片（roll 30°）伪造转头 → 不通过", not st83.passed)
check("  倾角确实超限", eye_roll_deg(lm_of(yaw=-0.30, roll=30.0)) > C.Liveness.ROLL_MAX_DEG)

# 8.4 对照：真实平滑转头（roll 正常）→ 通过
s84 = LivenessSession(n_actions=1, rng=random.Random(24))
force_action(s84, ACTION_LEFT)
st84 = complete_action(s84)
check("对照：真实平滑转头 → 通过", st84.passed)


# ---------------------------------------------------------------- [9] 服务集成
print("\n[9] AttendService 集成：未过活体 → LIVENESS；通过 → 正常识别")


def synth(w=640, h=480, dx=0.0, dy=0.0, skin=(205, 215, 228)):
    """YuNet 验证过可检出的合成正脸（同 M4 自检，勿改色值）。"""
    img = np.full((h, w, 3), 190, np.uint8)
    cx, cy = w // 2 + dx, h // 2 + dy
    cv2.ellipse(img, (int(cx), int(cy)), (110, 145), 0, 0, 360,
                tuple(int(x) for x in skin), -1)
    for sx in (-1, 1):
        exx, eyy = int(cx + sx * 42), int(cy - 28)
        cv2.ellipse(img, (exx, eyy), (20, 12), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(img, (exx, eyy), 8, (45, 45, 45), -1)
    cv2.ellipse(img, (int(cx), int(cy + 22)), (14, 24), 0, 0, 360, (170, 180, 195), -1)
    cv2.ellipse(img, (int(cx), int(cy + 72)), (38, 14), 0, 0, 180, (120, 80, 90), 3)
    for k in range(3):
        cv2.line(img, (int(cx - 55), int(cy - 70 + k * 6)),
                 (int(cx + 55), int(cy - 70 + k * 6)), (150, 160, 175), 1)
    return img


def mk_face(cx=320.0, cy=240.0, w=200.0, h=240.0, yaw=0.0, mouth=0.0, score=0.95):
    """构造一行 (15,) 人脸记录：bbox + 5 点 + 置信度（跳过真实检测）。"""
    lm = lm_of(cx, cy, w, h, yaw, mouth).reshape(-1)
    return np.array([cx - w / 2, cy - h / 2, w, h, *lm.tolist(), score], np.float32)


det = FaceDetector()
rec = FaceRecognizer()
FACE = synth()

tmpdir = Path(tempfile.mkdtemp(prefix="live_"))
db_path = tmpdir / "t.db"
conn = rdb.connect(str(db_path))
conn.executescript((Path(__file__).resolve().parent / "schema.sql").read_text("utf-8"))
conn.commit()

C.Liveness.ENABLED = True
# ★ 下面这几节测的是**活体与打卡冷却**，与"多帧确认"无关。
#   多帧确认会把"做动作 → 回正脸 → 喂 1 帧 → 期望 OK"变成 CONFIRM，
#   所以这里置 1（= 关闭），否则断言全挂在无关的功能上。
#   多帧确认本身由 test_m4_attend.py [12] 节覆盖。
C.Recognize.CONFIRM_FRAMES = 1
pid, _ = person_repo.get_or_create(conn, "202311619", "张明", commit=True)
lm0 = det.landmarks_of(mk_face(yaw=0.0))
feat = rec.feature(FACE, lm0)
feature_repo.insert_feature(conn, pid, feat, quality=0.99, commit=True)

svc = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc.begin()
check("活体会话已建立", svc.liveness is not None)

# 固定出题为「向左转头」，便于断言
svc.liveness._actions = [ACTION_LEFT]
svc.liveness._idx = 0
svc.liveness._passed = False
svc.liveness._hold = 0
svc.liveness._rest_seen = False
svc.liveness._prev_yaw = svc.liveness._prev_mouth = None

r0 = svc.submit_frame(FACE, [mk_face(yaw=-0.30)])
check("★ 服务层：首帧即转头 → LIVENESS（不被放过）", r0.code == "LIVENESS", r0.code)

r1 = svc.submit_frame(FACE, [mk_face(yaw=0.0)])
check("未做动作 → code=LIVENESS", r1.code == "LIVENESS", r1.code)
check("LIVENESS 结果带活体状态", r1.liveness is not None)
check("LIVENESS 不写考勤", r1.marked is False)

for y in (-0.06, -0.12, -0.18, -0.24, -0.30, -0.30, -0.30):
    svc.submit_frame(FACE, [mk_face(yaw=y)])
check("平滑转头到位 → 活体通过", svc.liveness.passed)

r2 = svc.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 回正后正常识别打卡 OK", r2.code == "OK", f"{r2.code} {r2.message}")
check("打卡已写入", r2.marked is True)

r3 = svc.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 打卡成功后同一人不再被要求做动作（v2.5 冷却）",
      r3.code == "ALREADY", f"{r3.code} {r3.message}")
check("冷却对象 = 刚打卡成功的人", svc.cool_pid == pid, str(svc.cool_pid))


print("\n[10] 关闭活体 → 不再拦截（对照实验通道）")
C.Liveness.ENABLED = False
svc2 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc2.begin()
check("关闭时无活体会话", svc2.liveness is None)
r4 = svc2.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 关闭活体 → 直接识别（不再是 LIVENESS）", r4.code != "LIVENESS", r4.code)
C.Liveness.ENABLED = True

print("\n[11] ★ v2.5 打卡后不再重复弹指令（冷却 / 换人才重新出题）")
print("     用户实测：「动作做完、识别好了 —— 不要又弹指令」")


class StubRec:
    """按预设向量出特征的打桩识别器（M3/M4 自检同源手法）。"""

    def __init__(self):
        self.vec = None
        self.calls = 0

    def feature(self, frame, lm):
        self.calls += 1
        return self.vec


def force_action_left(sv):
    """把会话固定成「向左转头」且回到未通过（确定性测试用）。"""
    sv.liveness._actions = [ACTION_LEFT]
    sv.liveness._idx = 0
    sv.liveness._passed = False
    sv.liveness._hold = 0
    sv.liveness._rest_seen = False
    sv.liveness._prev_yaw = sv.liveness._prev_mouth = None
    sv.liveness._mouth_floor = float("inf")


def perform_left(sv):
    """平滑做完「向左转头」：**先站正拿中性起点**，再逐帧转过去。

    ★ 必须先给一帧中性：v2.2 的加固①要求"从中性姿态出发"，
      直接从 -0.06 起手永远满足不了 `_rest_seen`。
    """
    sv.submit_frame(FACE, [mk_face(yaw=0.0)])          # 中性起点
    for y in (-0.06, -0.12, -0.18, -0.24, -0.30, -0.30, -0.30):
        sv.submit_frame(FACE, [mk_face(yaw=y)])


conn2 = rdb.connect(str(tmpdir / "cool.db"))
conn2.executescript((Path(__file__).resolve().parent / "schema.sql").read_text("utf-8"))
conn2.commit()
pa, _ = person_repo.get_or_create(conn2, "202300001", "甲同学", commit=True)
pb, _ = person_repo.get_or_create(conn2, "202300002", "乙同学", commit=True)
e0 = np.zeros(128, np.float32); e0[0] = 1.0
e1 = np.zeros(128, np.float32); e1[1] = 1.0
feature_repo.insert_feature(conn2, pa, e0, quality=0.99, commit=True)
feature_repo.insert_feature(conn2, pb, e1, quality=0.99, commit=True)

stub = StubRec()
stub.vec = e0
svc3 = AttendService(detector=det, recognizer=stub, conn=conn2, own_conn=False)
svc3.begin()

force_action_left(svc3)
r = svc3.submit_frame(FACE, [mk_face(yaw=-0.30)])
check("冷却前：首帧即转头 → 仍是 LIVENESS", r.code == "LIVENESS", r.code)
perform_left(svc3)
check("平滑转头 → 活体通过", svc3.liveness.passed)

r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("回正 → 甲打卡成功", r.code == "OK", f"{r.code} {r.message}")
check("冷却对象 = 甲", svc3.cool_pid == pa, str(svc3.cool_pid))

# ── 核心断言：同一个人继续站在镜头前，不再被要求做动作 ────────────
_rs = [svc3.submit_frame(FACE, [mk_face(yaw=0.0)]) for _ in range(8)]
codes = [x.code for x in _rs]
check("★ 打卡后连续 8 帧都不再弹指令", "LIVENESS" not in codes, str(codes))
check("★ 这些帧是「本时段已记录」", set(codes) <= {"ALREADY"}, str(codes))
check("已打卡的人仍在场：活体保持通过", svc3.liveness.passed)
# ★ 2026-10-19（问题 16）：必须**明说**"这次为什么没让你做动作"，
#   否则用户会以为活体没生效（用户实测报"没有活体检测"）。
check("★ 冷却期结果带 liveness_skipped 标记",
      all(x.liveness_skipped for x in _rs), str([x.liveness_skipped for x in _rs]))

# ── 通过有效期会被"冷却"续期（否则 PASS_TTL 一到又弹一次）────────
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 0.1})   # ttl_frames = 2
bad = [svc3.submit_frame(FACE, [mk_face(yaw=0.0)]).code for _ in range(20)]
check("★ 冷却期内 PASS_TTL 到期也不重新弹指令",
      "LIVENESS" not in bad and svc3.liveness.passed, str(set(bad)))
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 6.0})

# ── 换人：镜头前来了一个「尚未打卡」的人 → 必须重新出题 ────────────
stub.vec = e1
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 换成尚未打卡的乙 → 重新出题（LIVENESS）", r.code == "LIVENESS", r.code)
check("冷却已清除", svc3.cool_pid is None, str(svc3.cool_pid))
check("活体回到未通过", not svc3.liveness.passed)
check("新指令是动作池里的一个", svc3.liveness.current_action in ACTION_POOL)

force_action_left(svc3)
perform_left(svc3)
check("乙做完动作 → 活体通过", svc3.liveness.passed)
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 乙打卡成功", r.code == "OK" and r.name == "乙同学",
      f"{r.code} {r.message}")
check("冷却对象换成乙", svc3.cool_pid == pb, str(svc3.cool_pid))

# ── 已打卡的另一个人出现 → 同样不必做动作 ────────────────────────
stub.vec = e0
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 已打卡的甲再次出现 → 不要求动作", r.code == "ALREADY",
      f"{r.code} {r.message}")
check("冷却对象切回甲", svc3.cool_pid == pa, str(svc3.cool_pid))

# ── ★ 「重新校验活体」：已打卡的人也要能被再要求一次（演示/验收入口）────
print("\n[11.4] ★ reset_liveness()：已打卡的人也能再要求一次动作（问题 16）")
check("reset_liveness 返回 True", svc3.reset_liveness() is True)
check("冷却已清除", svc3.cool_pid is None, str(svc3.cool_pid))
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 已打卡的人也会被要求做动作（LIVENESS）", r.code == "LIVENESS", r.code)
check("★ 免做动作被临时关掉（没被立刻放行）",
      r.liveness is not None and not r.liveness.passed)
force_action_left(svc3)
perform_left(svc3)
check("做完动作 → 活体通过", svc3.liveness.passed)
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 做完动作仍是「本时段已记录」（不重复写库）", r.code == "ALREADY", r.code)
check("强制标记用完即清", svc3._force_liveness is False,
      str(svc3._force_liveness))
check("★ 做完动作后不再标「跳过活体」（这次是真做了）",
      r.liveness_skipped is False, str(r.liveness_skipped))

# ── 免做动作兜底：活体被重置后，已打卡的人也不该被要求动作 ──────────
print("\n[11.5] 免做动作兜底（活体被重置后仍认出已打卡的人）")
svc3.liveness.reset()
svc3._cool_pid = None
svc3._courtesy_tick = 0
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 已打卡的人 → 免做动作，直接告知已记录", r.code == "ALREADY",
      f"{r.code} {r.message}")
check("活体被授予通过（免动作）", svc3.liveness.passed)
check("冷却对象 = 甲", svc3.cool_pid == pa, str(svc3.cool_pid))

# ── 反向守卫：未打卡的人**不许**蹭「免做动作」 ───────────────────
pc, _ = person_repo.get_or_create(conn2, "202300003", "丙同学", commit=True)
e2 = np.zeros(128, np.float32); e2[2] = 1.0
feature_repo.insert_feature(conn2, pc, e2, quality=0.99, commit=True)
svc3.reload_gallery()
stub.vec = e2
svc3.liveness.reset()
svc3._cool_pid = None
svc3._courtesy_tick = 0
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 未打卡的人仍必须做动作（免动作不乱放行）", r.code == "LIVENESS", r.code)
check("丙 确实不在已记录名单里", pc not in svc3._marked)

# ── 开关：HOLD_AFTER_MARK=False → 回到"打卡即重新出题"的旧行为 ─────
print("\n[11.6] 开关 HOLD_AFTER_MARK=False → 旧行为（打卡后立刻重新出题）")
C.reload_for_test(**{"Liveness.HOLD_AFTER_MARK": False})
pd_, _ = person_repo.get_or_create(conn2, "202300004", "丁同学", commit=True)
e3 = np.zeros(128, np.float32); e3[3] = 1.0
feature_repo.insert_feature(conn2, pd_, e3, quality=0.99, commit=True)
svc3.reload_gallery()
stub.vec = e3
svc3.liveness.reset()
svc3._cool_pid = None
force_action_left(svc3)
perform_left(svc3)
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("丁打卡成功", r.code == "OK", f"{r.code} {r.message}")
r = svc3.submit_frame(FACE, [mk_face(yaw=0.0)])
check("★ 旧行为：打卡后立刻重新出题（LIVENESS）", r.code == "LIVENESS", r.code)
check("旧行为下不设冷却对象", svc3.cool_pid is None, str(svc3.cool_pid))
C.reload_for_test(**{"Liveness.HOLD_AFTER_MARK": True})

conn2.close()

print("\n[12] refresh_pass / grant_pass 单元行为")
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 0.1})    # ttl_frames = 2
s12 = LivenessSession(n_actions=1, rng=random.Random(31))
complete_action(s12)
check("先通过", s12.passed)
for _ in range(6):
    s12.refresh_pass()
    s12.update(lm_of(), W, H)
check("★ refresh_pass 让通过态不过期", s12.passed)
s12b = LivenessSession(n_actions=1, rng=random.Random(32))
s12b.refresh_pass()
check("未通过时 refresh_pass 不伪造通过", not s12b.passed)
C.reload_for_test(**{"Liveness.PASS_TTL_SEC": 6.0})

s12c = LivenessSession(n_actions=1, rng=random.Random(33))
for _ in range(20):
    st12 = s12c.update(lm_of(), W, H)
check("grant_pass 之前是未通过", not st12.passed)
s12c.grant_pass("测试")
check("★ grant_pass 后即通过", s12c.passed)
check("grant_pass 给出通过态文案", "通过" in s12c.state.hint, s12c.state.hint)

conn.close()

print(f"\n通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
