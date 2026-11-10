"""v2.4 姿态规则自检：classify_pose / 配额 / 过渡带 / 放弃回滚。

为什么单开一个文件：**"必须采到左右脸才算完成"** 这条规则是本次改版的核心，
它一旦错，要么把用户卡死（永远完不成），要么放水（随便 5 张就过）。
所以把它单独守起来，和 M3 的业务自检分开。

不依赖摄像头：帧用合成脸 + **构造的 5 点**（`pose_row`），特征用打桩 recognizer。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core import config as C  # noqa: E402
from core.detector import FaceDetector  # noqa: E402
from repository import db as rdb, feature_repo, person_repo, photo_repo  # noqa: E402
from service import enroll_service as ES  # noqa: E402

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


# ================================================================ 工具
def unit(v):
    a = np.asarray(v, dtype=np.float32).reshape(-1).copy()
    n = float(np.linalg.norm(a))
    return a if n < 1e-12 else (a / n).astype(np.float32)


class FakeRec:
    """打桩识别器：每次给一个**互不相同**的单位向量（避免被去重）。"""

    def __init__(self):
        self.i = 0
        self.align_calls = 0

    def next_feat(self):
        f = unit(np.random.RandomState(1000 + self.i).rand(128))
        self.i += 1
        return f

    def feature(self, img, lm):
        return self.next_feat()

    def feature_raw(self, img, lm):
        return self.next_feat() * 3.0

    def align(self, img, lm):
        self.align_calls += 1
        return np.full((112, 112, 3), 128, np.uint8)


def synth(w=640, h=480, skin=(205, 215, 228)):
    """YuNet 验证过可检出的合成正脸（同 M3 自检，勿改色值）。"""
    img = np.full((h, w, 3), 190, np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(img, (cx, cy), (110, 145), 0, 0, 360,
                tuple(int(x) for x in skin), -1)
    for sx in (-1, 1):
        exx, eyy = int(cx + sx * 42), int(cy - 28)
        cv2.ellipse(img, (exx, eyy), (20, 12), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(img, (exx, eyy), 8, (45, 45, 45), -1)
    cv2.ellipse(img, (cx, cy + 22), (14, 24), 0, 0, 360, (170, 180, 195), -1)
    cv2.ellipse(img, (cx, cy + 72), (38, 14), 0, 0, 180, (120, 80, 90), 3)
    return img


def pose_row(yaw, cx=320.0, cy=240.0, w=200.0, h=240.0, score=0.95):
    """构造一行 (15,)：bbox + 5 点（按 yaw 平移鼻尖）+ 置信度。

    ★ 真实 YuNet 在合成脸上 yaw 恒为 0，没法测左右脸 → 直接喂 faces 行。
    """
    lm = np.array([
        [cx - w * 0.15, cy - h * 0.05], [cx + w * 0.15, cy - h * 0.05],
        [cx + yaw * w, cy + h * 0.05],
        [cx - w * 0.12, cy + h * 0.12], [cx + w * 0.12, cy + h * 0.12],
    ], dtype=np.float32)
    return np.array([cx - w / 2, cy - h / 2, w, h, *lm.reshape(-1).tolist(), score],
                    dtype=np.float32)


def lm_of(yaw, cx=320.0, cy=240.0, w=200.0, h=240.0):
    """只要 5 点（不包 bbox），喂给 classify_pose 用。"""
    return np.array([
        [cx - w * 0.15, cy - h * 0.05], [cx + w * 0.15, cy - h * 0.05],
        [cx + yaw * w, cy + h * 0.05],
        [cx - w * 0.12, cy + h * 0.12], [cx + w * 0.12, cy + h * 0.12],
    ], dtype=np.float32)


print("=== v2.4 姿态规则自检 ===")

# ---------------------------------------------------------------- [1] 阈值
print("\n[1] 阈值与配额常量")
check("FRONT_RATIO == config 的 FRONT_YAW_MAX",
      ES.FRONT_RATIO == C.Quality.FRONT_YAW_MAX, str(ES.FRONT_RATIO))
check("SIDE_RATIO == config 的 SIDE_YAW_MIN",
      ES.SIDE_RATIO == C.Quality.SIDE_YAW_MIN, str(ES.SIDE_RATIO))
check("0 < 正脸带 < 侧脸起点", 0.0 < ES.FRONT_RATIO < ES.SIDE_RATIO,
      f"{ES.FRONT_RATIO} / {ES.SIDE_RATIO}")
check("★ 侧脸起点 < 门控 G4 上限（否则侧脸根本过不了门控）",
      ES.SIDE_RATIO < C.Quality.NOSE_OFFSET_MAX,
      f"{ES.SIDE_RATIO} vs {C.Quality.NOSE_OFFSET_MAX}")
check("★ 配额 = 正脸3 + 左1 + 右1", ES.POSE_QUOTA == {"front": 3, "left": 1, "right": 1},
      str(ES.POSE_QUOTA))
check("配额之和 == MAX_SAMPLES", sum(ES.POSE_QUOTA.values()) == C.Recognize.MAX_SAMPLES,
      f"{sum(ES.POSE_QUOTA.values())} vs {C.Recognize.MAX_SAMPLES}")

# ---------------------------------------------------------------- [2] signed_yaw
print("\n[2] signed_yaw（带符号鼻偏）")
check("正对 ≈ 0", abs(ES.EnrollService.signed_yaw(lm_of(0.0), 200.0)) < 1e-6)
check("向右偏为正", abs(ES.EnrollService.signed_yaw(lm_of(0.2), 200.0) - 0.2) < 1e-5,
      str(ES.EnrollService.signed_yaw(lm_of(0.2), 200.0)))
check("向左偏为负", abs(ES.EnrollService.signed_yaw(lm_of(-0.2), 200.0) + 0.2) < 1e-5,
      str(ES.EnrollService.signed_yaw(lm_of(-0.2), 200.0)))
check("脸宽 0 → 0.0", ES.EnrollService.signed_yaw(lm_of(0.3), 0.0) == 0.0)
check("landmarks=None → 0.0", ES.EnrollService.signed_yaw(None, 200.0) == 0.0)

# ---------------------------------------------------------------- [3] classify_pose
print("\n[3] classify_pose：三桶 + 过渡带（边界必须精确）")
P = ES.EnrollService
check("yaw=0 → front", P.classify_pose(lm_of(0.0), 200.0) == "front")
check(f"yaw=+{ES.FRONT_RATIO}（边界含）→ front",
      P.classify_pose(lm_of(ES.FRONT_RATIO), 200.0) == "front")
check("yaw=+0.061（刚出正脸带）→ transition",
      P.classify_pose(lm_of(0.061), 200.0) == "transition")
check("yaw=+0.09（过渡带中）→ transition",
      P.classify_pose(lm_of(0.09), 200.0) == "transition")
check(f"yaw=+{ES.SIDE_RATIO}（边界含）→ right",
      P.classify_pose(lm_of(ES.SIDE_RATIO), 200.0) == "right")
check("yaw=+0.20 → right", P.classify_pose(lm_of(0.20), 200.0) == "right")
check(f"yaw=-{ES.SIDE_RATIO}（边界含）→ left",
      P.classify_pose(lm_of(-ES.SIDE_RATIO), 200.0) == "left")
check("yaw=-0.20 → left", P.classify_pose(lm_of(-0.20), 200.0) == "left")
check("yaw=-0.09 → transition", P.classify_pose(lm_of(-0.09), 200.0) == "transition")
check("landmarks=None → front（不阻塞）", P.classify_pose(None, 200.0) == "front")
check("脸宽 0 → front", P.classify_pose(lm_of(0.3), 0.0) == "front")
check("★ 方向语义：yaw<0 是 left（用户左转）",
      P.classify_pose(lm_of(-0.2), 200.0) == P.POSE_LEFT)
check("_pose_of 兼容层把过渡带并入 front",
      P._pose_of(lm_of(0.09), 200.0) == "front")

# ---------------------------------------------------------------- [4] 配额属性
print("\n[4] pose_missing / pose_complete / missing_text")
tmp = Path(tempfile.mkdtemp(prefix="poserules_"))
conn = rdb.connect(tmp / "t.db")
conn.executescript((Path(__file__).resolve().parent / "schema.sql").read_text("utf-8"))
conn.commit()

det = FaceDetector()
base = synth()
svc = ES.EnrollService(conn=conn, detector=det, recognizer=FakeRec(), save_photos=True)
svc.begin("7001", "配额测试")

check("初始 pose_missing = 满额", svc.pose_missing == {"front": 3, "left": 1, "right": 1},
      str(svc.pose_missing))
check("初始 pose_complete = False", svc.pose_complete is False)
check("初始 missing_text 列全", svc.missing_text() == "正脸×3、左侧脸、右侧脸",
      svc.missing_text())

svc._pose_counts = {"front": 2, "left": 1, "right": 0}
check("缺 1 正脸 + 1 右侧脸", svc.pose_missing == {"front": 1, "left": 0, "right": 1},
      str(svc.pose_missing))
check("missing_text 单数不带 ×1", svc.missing_text() == "正脸、右侧脸", svc.missing_text())
check("仍不算完成", svc.pose_complete is False)
svc._pose_counts = {"front": 3, "left": 1, "right": 1}
check("★ 配额齐 → pose_complete", svc.pose_complete is True)
check("配额齐 → missing_text = 无", svc.missing_text() == "无", svc.missing_text())
svc.abort()          # 收尾这个 svc

# ---------------------------------------------------------------- [5] 服务集成
print("\n[5] 服务集成：配额落库 / 过渡带不入库 / 封顶 / 旧样本")
_orig_photos = C.PHOTOS_DIR
C.PHOTOS_DIR = tmp / "photos"          # ★ 别把测试照片写进真实 face_data
C.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

svc = ES.EnrollService(conn=conn, detector=det, recognizer=FakeRec(), save_photos=True)
pid, _ = svc.begin("7001", "配额测试")


def feed(yaw):
    return svc.submit_frame(base, [pose_row(yaw)])


for k in range(3):
    rr = feed(0.0)
    check(f"正脸 {k + 1}/3 入库", rr.accepted, f"{rr.code} {rr.message}")
check("正脸桶 = 3", svc.pose_counts["front"] == 3, str(svc.pose_counts))

rr = feed(0.0)
check("★ 正脸超额 → POSE_FULL（不再无限收正脸）", rr.code == "POSE_FULL",
      f"{rr.code} {rr.message}")

rr = feed(0.09)
check("★ 过渡带 → code=POSE 且不入库",
      rr.code == "POSE" and svc.total_saved == 3, f"{rr.code} {svc.total_saved}")

rr = feed(-0.16)
check("左侧脸入库", rr.accepted and svc.pose_counts["left"] == 1, f"{rr.code} {rr.message}")
rr = feed(0.16)
check("右侧脸入库 → 凑满 5", rr.accepted and svc.total_saved == 5, f"{rr.code}")
check("★ pose_complete = True", svc.pose_complete is True)
check("all_done 标记", rr.all_done is True)
check("完成文案含'完成'", "完成" in rr.message, rr.message)

rows = feature_repo.list_rows(conn, pid)
poses = [r["pose"] for r in rows]
check("★ 5 条样本都带 pose", all(p in ("front", "left", "right") for p in poses), str(poses))
check("★ 正脸 3 条", poses.count("front") == 3, str(poses))
check("★ 左 1 / 右 1", poses.count("left") == 1 and poses.count("right") == 1, str(poses))
pc = feature_repo.pose_counts(conn, pid)
check("pose_counts 从库读回正确",
      pc == {"front": 3, "left": 1, "right": 1, "unlabeled": 0}, str(pc))
svc.abort()

# 旧样本（pose=NULL）占满 5 张 → LEGACY，不允许再塞
pid_old, _ = person_repo.get_or_create(conn, "7002", "旧样本", commit=True)
for k in range(5):
    feature_repo.insert_feature(conn, pid_old,
                                unit(np.random.RandomState(200 + k).rand(128)), commit=True)
svc2 = ES.EnrollService(conn=conn, detector=det, recognizer=FakeRec(), save_photos=False)
svc2.begin("7002", "旧样本")
check("旧样本 pose_counts 全 0", svc2.pose_counts == {"front": 0, "left": 0, "right": 0},
      str(svc2.pose_counts))
rr = svc2.submit_frame(base, [pose_row(0.0)])
check("★ 旧样本占满 → LEGACY（不会超上限）", rr.code == "LEGACY",
      f"{rr.code} {rr.message}")
check("  未新增样本", svc2.total_saved == 5, str(svc2.total_saved))
check("  提示引导「重新采集」", "重新采集" in rr.action, rr.action)
svc2.abort()

# ---------------------------------------------------------------- [6] 放弃回滚
print("\n[6] 「放弃录入」= 回滚本次会话新增（不是清空该人全部）")
svc3 = ES.EnrollService(conn=conn, detector=det, recognizer=FakeRec(), save_photos=True)
pid_new, _ = svc3.begin("7003", "新人")
for _ in range(2):
    svc3.submit_frame(base, [pose_row(0.0)])
check("先采 2 张", feature_repo.count(conn, pid_new) == 2,
      str(feature_repo.count(conn, pid_new)))
rolled = svc3.abort_rollback()
check("★ 回滚返回 2", rolled == 2, str(rolled))
check("★ 新人回到 0 张", feature_repo.count(conn, pid_new) == 0,
      str(feature_repo.count(conn, pid_new)))
check("  照片记录也回滚", photo_repo.count(conn, pid_new) == 0,
      str(photo_repo.count(conn, pid_new)))
check("★ 本次新建的空壳档案被清掉", not person_repo.exists(conn, "7003"))

# 老人（已有样本）重录 → 放弃 → 原有样本必须保留
pid_o2, _ = person_repo.get_or_create(conn, "7004", "老人", commit=True)
feature_repo.insert_feature(conn, pid_o2,
                            unit(np.random.RandomState(900).rand(128)), commit=True)
svc4 = ES.EnrollService(conn=conn, detector=det, recognizer=FakeRec(), save_photos=False)
svc4.begin("7004", "老人")
rr = svc4.submit_frame(base, [pose_row(0.0)])
check("重录时新增 1 张", rr.accepted and feature_repo.count(conn, pid_o2) == 2,
      str(feature_repo.count(conn, pid_o2)))
rolled = svc4.abort_rollback()
check("★ 回滚只删本次新增 1 张", rolled == 1, str(rolled))
check("★ 原有样本保留（剩 1 张）", feature_repo.count(conn, pid_o2) == 1,
      str(feature_repo.count(conn, pid_o2)))
check("★ 老人档案仍在", person_repo.exists(conn, "7004"))

C.PHOTOS_DIR = _orig_photos            # 还原
conn.close()

print(f"\n通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
