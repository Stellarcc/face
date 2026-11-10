"""M4-2 自检：service/attend_service.py（识别 + 打卡 + 去重 + 诊断字段）。

用**临时数据库**跑，不碰用户的 face_data/attendance.db。
覆盖实施方案 T4-5~T4-8 与验收 A4-5 / A4-6 / A4-7 / A4-8 / A4-10 / A4-12。

合成脸的检测与识别用 M3 自检里验证过可检出的合成正脸；
这里主要验证**业务逻辑**（门控后的分支、写库、去重、时段、诊断字段），
所以对「能否真的认出合成脸」只做宽松断言（同一张图喂两次必然同人）。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2

from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer, l2_normalize
from core.matcher import Matcher
from core import quality_gate as gate
from repository import db as rdb
from repository import attendance_repo as att_repo, feature_repo, person_repo
from service.attend_service import AttendService, session_key_of

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


print("=== M4-2 service/attend_service.py 自检 ===")


# ---------------------------------------------------------------- 合成脸
def synth(w=640, h=480, dx=0.0, dy=0.0, skin=(205, 215, 228)):
    """YuNet 验证过可检出的合成正脸（同 M3 自检，勿改色值）。"""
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


det = FaceDetector()
rec = FaceRecognizer()
FACE = synth()
check("合成脸可检出", det.detect(FACE) is not None and len(det.detect(FACE)) >= 1)

# ★ 合成脸的 YuNet 置信度天花板实测 ~0.75~0.81，天然低于 SCORE_MIN=0.85
#   （M3 自检 test_m3_enroll.py 已记录同一现象）。
#   本文件要测的是**门控之后的业务逻辑**（匹配、写库、去重、时段、诊断字段），
#   所以按 M3 的做法临时下调 SCORE_MIN，末尾恢复。
#   ★ 不能为了"测得过"就把 SCORE_MIN 永久改小 —— 那是真机阈值，只在测试内降。
C.reload_for_test(**{"Quality.SCORE_MIN": 0.5})
check("测试期 SCORE_MIN 下调到 0.5（合成脸可过 G5）", C.Quality.SCORE_MIN == 0.5,
      str(C.Quality.SCORE_MIN))

# ★ 活体门（2026-10-16 新增）会把"只喂帧、不做动作"的识别全拦成 LIVENESS。
#   本文件的职责是测**门控之后的识别 / 打卡业务逻辑**，活体另有
#   tools/test_liveness.py 专项覆盖，故这里关掉活体，保持职责单一。
C.reload_for_test(**{"Liveness.ENABLED": False})
check("测试期关闭活体（专项见 test_liveness.py）", C.Liveness.ENABLED is False,
      str(C.Liveness.ENABLED))

# ★ 多帧确认（v2.9）会把"只喂一帧"的断言全变成 CONFIRM（不写库）。
#   本节测的是**单帧语义**（门控 / 匹配 / 写库 / 诊断字段），所以把它置 1；
#   多帧确认本身在文件末尾 [12] 节单独覆盖。
#   —— 这与"新增前置关卡必须给下游一个关掉它的开关"是同一条教训（问题 12）。
C.reload_for_test(**{"Recognize.CONFIRM_FRAMES": 1})
check("测试期关闭多帧确认（专项见 [12] 节）", C.Recognize.CONFIRM_FRAMES == 1,
      str(C.Recognize.CONFIRM_FRAMES))


# ---------------------------------------------------------------- 临时库
tmpdir = Path(tempfile.mkdtemp(prefix="m4attend_"))
db_path = tmpdir / "t.db"
conn = rdb.connect(str(db_path))
schema = Path(__file__).resolve().parent / "schema.sql"
conn.executescript(schema.read_text(encoding="utf-8"))
conn.commit()
check("临时库建表成功", True)


def fresh_db():
    """每节前清空数据，保证互不干扰。"""
    conn.execute("DELETE FROM attendance")
    conn.execute("DELETE FROM face_photo")
    conn.execute("DELETE FROM face_feature")
    conn.execute("DELETE FROM person")
    conn.commit()


print("\n[1] session_key_of（A4-7 上午/下午）")
from datetime import datetime
check("上午 → AM", session_key_of(datetime(2026, 10, 14, 9, 30)).endswith("-AM"),
      session_key_of(datetime(2026, 10, 14, 9, 30)))
check("下午 → PM", session_key_of(datetime(2026, 10, 14, 14, 0)).endswith("-PM"),
      session_key_of(datetime(2026, 10, 14, 14, 0)))
check("11:59 仍算 AM", session_key_of(datetime(2026, 10, 14, 11, 59)).endswith("-AM"))
check("12:00 转为 PM", session_key_of(datetime(2026, 10, 14, 12, 0)).endswith("-PM"))
check("含日期", session_key_of(datetime(2026, 10, 14, 9)).startswith("2026-10-14-"))


print("\n[2] begin() 加载 gallery / 空库提示（T4-1）")
fresh_db()
svc = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
n = svc.begin()
check("空库 begin 返回 0", n == 0, str(n))
check("active=True", svc.active)
r = svc.submit_frame(FACE)
check("★ 空库识别 → EMPTY 提示先录入", r.code == "EMPTY", r.code)
check("空库提示含「录入」", "录入" in r.message, r.message)


print("\n[3] 正常人脸 → 识别 + 打卡（A4-1 / A4-5）")
fresh_db()
pid, _ = person_repo.get_or_create(conn, "202311619", "张明", commit=True)
# 用合成脸提特征入库（这样 FACE 就是"已录入的人"）
fs = det.detect(FACE)
lm = det.landmarks_of(fs[0])
feat = rec.feature(FACE, lm)
feature_repo.insert_feature(conn, pid, feat, quality=0.99, commit=True)

svc2 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
n2 = svc2.begin()
check("begin 加载到 1 行特征", n2 == 1, str(n2))
check("n_persons=1", svc2.matcher.n_persons == 1)

r2 = svc2.submit_frame(FACE)
check("★ 已录入的人被识别（A4-1）", r2.identified, r2.message)
check("姓名正确", r2.name == "张明", r2.name)
check("★ 相似度在 0~1（A4-2）", 0.0 <= r2.similarity <= 1.0, str(r2.similarity))
check("相似度很高（同一张图）", r2.similarity > 0.99, str(r2.similarity))
check("★ 已写入考勤（A4-5）", r2.marked, r2.message)
check("code=OK", r2.code == "OK", r2.code)
rows = att_repo.list_session(conn, svc2.session_key)
check("库里确实多了一条", len(rows) == 1, str(len(rows)))


print("\n[4] ★ 四个诊断字段落库（A4-10 硬门槛）")
rows = att_repo.list_session(conn, svc2.session_key)
if not rows:
    check("前置：应有一条考勤记录", False, "第 3 节未写入，后续断言无意义")
    row = None
else:
    check("前置：有一条考勤记录", True)
    row = rows[0]


def rv(r, key):
    """安全取 sqlite3.Row 字段（Row 没有 .get()）。"""
    if r is None:
        return None
    return r[key] if key in r.keys() else None


check("similarity 非空", rv(row, "similarity") is not None, str(rv(row, "similarity")))
check("runner_up_sim 非空", rv(row, "runner_up_sim") is not None, str(rv(row, "runner_up_sim")))
check("★ sharpness 非空（A4-10）", rv(row, "sharpness") is not None, str(rv(row, "sharpness")))
check("★ brightness 非空（A4-10）", rv(row, "brightness") is not None, str(rv(row, "brightness")))
check("method=face", rv(row, "method") == "face", str(rv(row, "method")))
check("sharpness 与帧指标一致",
      rv(row, "sharpness") is not None
      and abs(float(rv(row, "sharpness")) - float(r2.metrics.get("sharpness", -1))) < 1e-6,
      f"{rv(row, 'sharpness')} vs {r2.metrics.get('sharpness')}")
check("brightness 与帧指标一致",
      rv(row, "brightness") is not None
      and abs(float(rv(row, "brightness")) - float(r2.metrics.get("brightness", -1))) < 1e-6,
      f"{rv(row, 'brightness')} vs {r2.metrics.get('brightness')}")


print("\n[5] ★ 同人同时段再次打卡被拦（A4-6，T4-7）")
r3 = svc2.submit_frame(FACE)
check("★ 第二次被拦（A4-6）", not r3.marked, r3.message)
check("code=ALREADY", r3.code == "ALREADY", r3.code)
check("提示含「已」记录", "已" in r3.message, r3.message)
check("库里仍然只有一条", att_repo.count_session(conn, svc2.session_key) == 1,
      str(att_repo.count_session(conn, svc2.session_key)))


print("\n[6] 上午 / 下午算两个时段（A4-7）")
am = session_key_of(datetime(2026, 10, 14, 9))
pm = session_key_of(datetime(2026, 10, 14, 14))
check("AM ≠ PM", am != pm, f"{am} / {pm}")
# ★ 用一个**全新的 person**，避免与第 5 节的今日时段记录撞唯一索引
pid_t, _ = person_repo.get_or_create(conn, "T001", "时段测试", commit=True)
aid_am, ins_am = att_repo.mark(conn, pid_t, am, commit=True)
aid_pm, ins_pm = att_repo.mark(conn, pid_t, pm, commit=True)
check("AM 新插入", ins_am, str(ins_am))
check("★ PM 也能插入（两个时段各一条，A4-7）", ins_pm, str(ins_pm))
check("AM 重复插入被拒", not att_repo.mark(conn, pid_t, am, commit=True)[1])
conn.execute("DELETE FROM attendance")
conn.commit()


print("\n[7] ★ face_status='disabled' 的人不能打卡（A4-8，T4-5）")
fresh_db()
pid_d, _ = person_repo.get_or_create(conn, "D001", "被注销者", commit=True)
feature_repo.insert_feature(conn, pid_d, feat, commit=True)
person_repo.set_face_status(conn, "D001", "disabled", commit=True)

svc3 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
n3 = svc3.begin()
check("★ disabled 的人不进 gallery（T4-5）", n3 == 0, str(n3))
check("gallery 为空", svc3.matcher.empty)
r4 = svc3.submit_frame(FACE)
check("★ disabled 者无法打卡（A4-8）", not r4.identified, r4.message)
check("code=EMPTY（库对他等于空）", r4.code == "EMPTY", r4.code)


print("\n[8] ★ 陌生人被拒识（A4-3 / A4-4）")
fresh_db()
pid_a, _ = person_repo.get_or_create(conn, "A001", "甲", commit=True)
feat_a = l2_normalize(np.random.default_rng(1).standard_normal(128).astype(np.float32))
feature_repo.insert_feature(conn, pid_a, feat_a, commit=True)

svc4 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc4.begin()
# 把陌生人的"特征"直接喂给 matcher，绕过检测（测拒识逻辑）
stranger = l2_normalize(np.random.default_rng(999).standard_normal(128).astype(np.float32))
mr = svc4.matcher.match(stranger)
check("★ 陌生人被拒识（A4-3）", not mr.matched, mr.message)
check("拒识 code=UNKNOWN", mr.code == "UNKNOWN", mr.code)
n_rej = sum(1 for i in range(10)
            if not svc4.matcher.match(
                l2_normalize(np.random.default_rng(2000 + i).standard_normal(128).astype(np.float32))
            ).matched)
check("★ 10 张陌生脸全拒识（A4-4）", n_rej == 10, f"{n_rej}/10")
check("拒识未写入任何考勤", att_repo.count_session(conn, svc4.session_key) == 0,
      str(att_repo.count_session(conn, svc4.session_key)))


print("\n[9] ★ gallery 刷新（A4-12 / T4-8）")
fresh_db()
svc5 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc5.begin()
check("开始为空库", svc5.matcher.empty)
# 模拟"录入成功"：写库后调 reload_gallery
pid_n, _ = person_repo.get_or_create(conn, "N001", "新人", commit=True)
feature_repo.insert_feature(conn, pid_n, feat, commit=True)
check("★ 未刷新前 gallery 仍为空（快照语义 → 需显式/自动刷新）", svc5.matcher.empty)
n5 = svc5.reload_gallery()
check("★ reload 后立刻可识别（A4-12）", n5 == 1, str(n5))
r5 = svc5.submit_frame(FACE)
check("★ 新录入的人立即可被识别（A4-12）", r5.identified and r5.name == "新人", r5.message)
check("并成功打卡", r5.marked, r5.message)


print("\n[9.5] ★ 自动刷新 gallery（2026-10-19，用户实测：录完/删完必须手点刷新）")
fresh_db()
# 老生：特征取 -feat，保证与 FACE 的查询特征**必然不相似**（确定性的"别人"）
pid_old, _ = person_repo.get_or_create(conn, "R001", "老生", commit=True)
feature_repo.insert_feature(conn, pid_old, l2_normalize(-feat), pose="front",
                            commit=True)
svc9 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc9.begin()
check("gallery 初始 1 条", svc9.matcher.n_features == 1, str(svc9.matcher.n_features))

# ★ 关键：用**另一个连接**写入 —— 模拟"录入页 / 另一个进程"刚录完一个人
#   （同一连接的写入不会改变自己的 data_version，所以必须换连接）
conn_w = rdb.connect(str(db_path))
pid_new, _ = person_repo.get_or_create(conn_w, "R002", "刚录的", commit=True)
feature_repo.insert_feature(conn_w, pid_new, feat, pose="front", commit=True)
check("写入后库里 2 条特征", feature_repo.count_all(conn_w) == 2,
      str(feature_repo.count_all(conn_w)))

# 轮询关成"几乎不查"（≈旧行为）→ 认不出，这正是用户遇到的现象
C.reload_for_test(**{"Recognize.GALLERY_POLL_FRAMES": 10 ** 6})
r9a = svc9.submit_frame(FACE)
check("★ 不自动刷新时：刚录的人认不出（用户报的现象）",
      r9a.code == "UNKNOWN", r9a.code)
check("gallery 仍是 1 条（快照没变）", svc9.matcher.n_features == 1,
      str(svc9.matcher.n_features))

# 打开轮询（每帧查一次 data_version）→ 自动刷新并认出
C.reload_for_test(**{"Recognize.GALLERY_POLL_FRAMES": 1})
r9b = svc9.submit_frame(FACE)
check("★ 自动刷新后：立刻认出来了（不用手点「刷新名单」）",
      r9b.identified and r9b.name == "刚录的", f"{r9b.code} {r9b.name}")
check("gallery 已变 2 条", svc9.matcher.n_features == 2,
      str(svc9.matcher.n_features))
check("自动刷新计数 = 1", svc9.gallery_reloads == 1, str(svc9.gallery_reloads))

# ★ 删除同样要自动生效：删掉的人不该还能被认出来
feature_repo.delete_by_person(conn_w, pid_new)
r9c = svc9.submit_frame(FACE)
check("★ 删除后自动刷新：认不出已删的人", r9c.code == "UNKNOWN", r9c.code)
check("gallery 回到 1 条", svc9.matcher.n_features == 1,
      str(svc9.matcher.n_features))

# 开关关掉 → 不再自动刷新（对照通道）
C.reload_for_test(**{"Recognize.AUTO_RELOAD_GALLERY": False,
                     "Recognize.GALLERY_POLL_FRAMES": 1})
n_before = svc9.gallery_reloads
person_repo.get_or_create(conn_w, "R003", "第三位", commit=True)
svc9.submit_frame(FACE)
check("★ AUTO_RELOAD_GALLERY=False → 不再自动刷新（对照）",
      svc9.gallery_reloads == n_before, str(svc9.gallery_reloads))
C.reload_for_test(**{"Recognize.AUTO_RELOAD_GALLERY": True,
                     "Recognize.GALLERY_POLL_FRAMES": 20})
conn_w.close()


print("\n[10] ★ 多脸：取「主脸」识别，不再整帧放弃（2026-10-15 改版）")
fresh_db()
pid_m, _ = person_repo.get_or_create(conn, "M001", "多人测试", commit=True)
feature_repo.insert_feature(conn, pid_m, feat, commit=True)
svc6 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc6.begin()

blank = np.full((480, 640, 3), 190, np.uint8)
r_blank = svc6.submit_frame(blank)
check("空画面 → NO_FACE", r_blank.code == "NO_FACE", r_blank.code)
check("提示让用户进入画面", "画面" in r_blank.message, r_blank.message)

# 两张脸：并排摆两个完整合成脸（不要 resize 压扁 —— 压扁后 YuNet 只检出一张）
left = synth(w=640, h=480)
right = synth(w=640, h=480)
two = np.hstack([left, right])          # 1280×480，两张完整的脸
faces_two = det.detect(two)
n_two = 0 if faces_two is None else len(faces_two)
check(f"并排双脸被检出 {n_two} 张（≥2 才有意义）", n_two >= 2, str(n_two))

r_two = svc6.submit_frame(two)
# ★ 核心回归：原实现这里必然返回 MULTI_FACE（整帧放弃），改版后必须继续走识别
check("★ 多脸不再整帧放弃（不再是 MULTI_FACE）",
      r_two.code != "MULTI_FACE", f"{r_two.code} {r_two.message}")
check("★ 记录了脸数", r_two.n_faces >= 2, str(r_two.n_faces))
check("★ 给出了主脸下标", 0 <= r_two.primary_index < r_two.n_faces,
      f"primary={r_two.primary_index} n={r_two.n_faces}")
check("★ 走完了识别流程（拿到确定结果）",
      r_two.code in ("OK", "ALREADY", "UNCERTAIN", "UNKNOWN", "EMPTY",
                     "G0", "G1", "G2", "G3", "G4", "G5"),
      f"{r_two.code} {r_two.message}")

# ── _pick_primary 纯逻辑：面积最大者为「主脸」──
faces_big = np.array([
    [10, 10, 50, 50],        # 面积 2500（小，背景）
    [200, 100, 200, 200],    # 面积 40000（大 → 主脸）
    [400, 10, 60, 60],       # 面积 3600
], dtype=np.float32)
pi = svc6._pick_primary(faces_big, (480, 640, 3))
check("★ 主脸 = 面积最大者", pi == 1, str(pi))

# ── 面积接近（<10% 差）时取更靠近画面中心的 ──
faces_tie = np.array([
    [0, 0, 100, 100],        # 面积 10000，中心 (50,50)，偏左上
    [270, 190, 100, 100],    # 面积 10000，中心 (320,240)，正中
], dtype=np.float32)
pi2 = svc6._pick_primary(faces_tie, (480, 640, 3))
check("★ 面积接近 → 取更靠中心的", pi2 == 1, str(pi2))

# ── 单张脸时 direct 返回 0（_process 里 n==1 走快捷路径）──
check("单脸 → primary=0",
      svc6._pick_primary(np.array([[1, 1, 10, 10]], dtype=np.float32),
                         (480, 640, 3)) == 0)

r_none = svc6.submit_frame(None)
check("None 帧 → ERR 不抛", r_none.code == "ERR", r_none.code)
r_empty = svc6.submit_frame(np.zeros((0, 0, 3), np.uint8))
check("空帧 → ERR 不抛", r_empty.code == "ERR", r_empty.code)


print("\n[11] ★ 人工确认补记（A4-11 兜底出口）")
fresh_db()
pid_c, _ = person_repo.get_or_create(conn, "C001", "需确认者", commit=True)
feature_repo.insert_feature(conn, pid_c, feat, commit=True)
svc7 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc7.begin()
r7 = svc7.mark_manual(pid_c)
check("★ 人工补记成功", r7.marked, r7.message)
check("method=manual", att_repo.list_session(conn, svc7.session_key)[0]["method"] == "manual")
check("姓名带出来", r7.name == "需确认者", r7.name)
r7b = svc7.mark_manual(pid_c)
check("重复补记被拦", not r7b.marked and r7b.code == "ALREADY", r7b.code)


print("\n[12] 逐帧统计（可观测性，与 M3 同源设计）")
svc7._code_counts = {}
svc7.submit_frame(blank)
svc7.submit_frame(FACE)
svc7.submit_frame(np.zeros((0, 0, 3), np.uint8))
cc = svc7.code_counts
check("code_counts 有数据", len(cc) >= 2, str(cc))
check("total_frames 汇总", svc7.total_frames == sum(cc.values()), str(svc7.total_frames))
check("summarize 含中文", "帧" in svc7.summarize(), svc7.summarize())
check("code_counts 是副本", svc7.code_counts is not svc7._code_counts)


print("\n[13] 纯逻辑：uncertain（相似脸）不自动打卡")
fresh_db()
pid_u1, _ = person_repo.get_or_create(conn, "U001", "同学甲", commit=True)
pid_u2, _ = person_repo.get_or_create(conn, "U002", "同学乙", commit=True)
base = l2_normalize(np.random.default_rng(30).standard_normal(128).astype(np.float32))


def near(b, cos, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(128).astype(np.float32)
    v = v - float(np.dot(v, b)) * b
    v = l2_normalize(v)
    s = float(np.sqrt(max(0.0, 1 - cos * cos)))
    return l2_normalize(cos * b + s * v)


feature_repo.insert_feature(conn, pid_u1, near(base, 0.80, 31), commit=True)
feature_repo.insert_feature(conn, pid_u2, near(base, 0.76, 32), commit=True)
svc8 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc8.begin()
mru = svc8.matcher.match(base)
check("相似脸 → uncertain", mru.uncertain, f"gap={mru.gap:.3f}")
check("uncertain 时 matcher 仍给 matched=True（供界面显示疑似人）",
      mru.matched, str(mru.matched))
check("提示里点名第二相似的人", "同学乙" in mru.message, mru.message)
check("★ uncertain 不经 mark 路径 → 库里 0 条（相似脸不自动打卡）",
      att_repo.count_session(conn, svc8.session_key) == 0,
      str(att_repo.count_session(conn, svc8.session_key)))


print("\n[14] finish / 生命周期")
svc8.finish()
check("finish 后 active=False", not svc8.active)
check("外部连接未被关闭（own_conn=False）",
      conn.execute("SELECT 1").fetchone() is not None)
n_after = conn.execute("SELECT COUNT(*) c FROM person").fetchone()["c"]
check("finish 不删数据", n_after == 2, str(n_after))


print("\n[14.5] ★ 多帧确认（v2.9）：连续 2 帧命中同一人才写库")
#  目的：防"某一帧恰好超阈值"（抖动 / 运动模糊 / 瞬间表情）导致的偶发误打卡。
#  ★ 最关键的断言是「断帧必须归零」—— 否则 streak 会跨时间累计，
#    10 秒前出现 1 帧 + 现在出现 1 帧 = 假连续，等于没做保护。
C.reload_for_test(**{"Recognize.CONFIRM_FRAMES": 2})
fresh_db()
pid_s, _ = person_repo.get_or_create(conn, "S001", "确认测试", commit=True)
feature_repo.insert_feature(conn, pid_s, feat, commit=True)
svc_c = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc_c.begin()

s1 = svc_c.submit_frame(FACE)
check("第 1 帧 → CONFIRM", s1.code == "CONFIRM", s1.code)
check("★ 第 1 帧不写考勤",
      att_repo.count_session(conn, svc_c.session_key) == 0,
      str(att_repo.count_session(conn, svc_c.session_key)))
check("CONFIRM 带进度 1/2", "1/2" in s1.message, s1.message)
check("CONFIRM 不算 marked", s1.marked is False)

s2 = svc_c.submit_frame(FACE)
check("★ 第 2 帧（连续）→ OK 且已写库",
      s2.code == "OK" and s2.marked is True, f"{s2.code} {s2.marked}")
check("★ 库里现在 1 条",
      att_repo.count_session(conn, svc_c.session_key) == 1,
      str(att_repo.count_session(conn, svc_c.session_key)))

s3 = svc_c.submit_frame(FACE)
check("已打卡的人直接 ALREADY（不该闪一下确认中）",
      s3.code == "ALREADY", s3.code)

# ── 断帧必须打断 streak ──────────────────────────────────────
fresh_db()
pid_t, _ = person_repo.get_or_create(conn, "S002", "断帧测试", commit=True)
feature_repo.insert_feature(conn, pid_t, feat, commit=True)
svc_c2 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc_c2.begin()

b1 = svc_c2.submit_frame(FACE)
check("（断帧场景）第 1 帧 CONFIRM", b1.code == "CONFIRM", b1.code)
blank_frame = np.full((480, 640, 3), 128, np.uint8)
bb = svc_c2.submit_frame(blank_frame)
check("中间一帧无人脸 → NO_FACE", bb.code == "NO_FACE", bb.code)
b2 = svc_c2.submit_frame(FACE)
check("★★ 断帧后再来一帧仍是 CONFIRM（必须重新数）",
      b2.code == "CONFIRM", b2.code)
check("★★ 断帧场景仍未写库",
      att_repo.count_session(conn, svc_c2.session_key) == 0)
b3 = svc_c2.submit_frame(FACE)
check("★ 真正连续的第 2 帧才 OK", b3.code == "OK", b3.code)
svc_c2.finish()

# ── 开关置 1 = 回到旧行为 ────────────────────────────────────
C.reload_for_test(**{"Recognize.CONFIRM_FRAMES": 1})
fresh_db()
pid_u, _ = person_repo.get_or_create(conn, "S003", "旧行为", commit=True)
feature_repo.insert_feature(conn, pid_u, feat, commit=True)
svc_c3 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc_c3.begin()
u1 = svc_c3.submit_frame(FACE)
check("★ CONFIRM_FRAMES=1 → 首帧即打卡（旧行为）",
      u1.code == "OK" and u1.marked is True, u1.code)
check("此时不会产生 CONFIRM 计数",
      svc_c3._code_counts.get("CONFIRM", 0) == 0, str(svc_c3._code_counts))
svc_c3.finish()
svc_c.finish()
C.reload_for_test(**{"Recognize.CONFIRM_FRAMES": 2})   # 恢复默认，供下面参考


print("\n[15] ★ 门控回归：恢复 SCORE_MIN，合成脸必须被 G5 拦下")
C.reload_for_test(**{"Quality.SCORE_MIN": 0.85})
check("SCORE_MIN 已恢复 0.85", C.Quality.SCORE_MIN == 0.85, str(C.Quality.SCORE_MIN))
fresh_db()
pid_g, _ = person_repo.get_or_create(conn, "G001", "门控测试", commit=True)
feature_repo.insert_feature(conn, pid_g, feat, commit=True)
svc9 = AttendService(detector=det, recognizer=rec, conn=conn, own_conn=False)
svc9.begin()
r_g = svc9.submit_frame(FACE)
check("★ 恢复阈值后合成脸被 G5 拦（证明确实恢复了）", r_g.code == "G5", r_g.code)
check("G5 未写库", att_repo.count_session(conn, svc9.session_key) == 0)
svc9.finish()


# ---------------------------------------------------------------- 收尾
rdb.close(conn)
import shutil
try:
    shutil.rmtree(tmpdir, ignore_errors=True)
except Exception:
    pass

print(f"\n=== 结果：{PASS} 通过 / {FAIL} 失败 ===")
sys.exit(1 if FAIL else 0)
