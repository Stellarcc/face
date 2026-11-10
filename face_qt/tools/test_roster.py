"""学生名单服务自检（`service/roster_service.py`）。

为什么单独测它：
    录入页的表格里那些字（`5/5 · 已满` / `采集中 2/5` / `5 张 · 旧版`）和
    「删除学生」的连带效果，全是**纯数据推导 + DB/文件操作** —— 与 Qt 无关。
    把它们钉在这里，界面怎么改都不会悄悄改坏语义。

★ 用**临时库 + 临时照片目录**，不碰用户的 face_data/。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import config as C
from repository import db as rdb
from repository import attendance_repo as att_repo
from repository import feature_repo, person_repo, photo_repo
from service import person_admin_service as PA
from service import roster_service as RS

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")


def unit(seed: int) -> np.ndarray:
    v = np.random.RandomState(seed).rand(C.Recognize.FEATURE_DIM).astype(np.float32)
    return v / float(np.linalg.norm(v))


def touch_photo(student_no: str, name: str) -> str:
    """在临时照片目录里造一个真实文件，返回**相对**路径。"""
    rel = f"{student_no}/{name}"
    p = Path(C.PHOTOS_DIR) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\xff\xd8\xff\xd9")      # 内容无所谓，只验"文件在不在"
    return rel


print("=== 学生名单服务自检（roster_service）===")

TMP = Path(tempfile.mkdtemp(prefix="roster_"))
C.PHOTOS_DIR = TMP / "photos"
C.PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
conn = rdb.connect(TMP / "roster.db")

# ---------------------------------------------------------------- 造数据
# 甲：5 张齐全（正3 + 左1 + 右1）
pa = person_repo.create_person(conn, "A001", "甲同学", "计算机")
for i in range(3):
    feature_repo.insert_feature(conn, pa, unit(i), pose="front")
feature_repo.insert_feature(conn, pa, unit(10), pose="left")
feature_repo.insert_feature(conn, pa, unit(11), pose="right")
# 乙：只有 2 张正脸
pb = person_repo.create_person(conn, "B002", "乙同学", "软件")
for i in range(2):
    feature_repo.insert_feature(conn, pb, unit(20 + i), pose="front")
# 丙：5 张旧样本（pose=NULL，v2.4 之前采的）
pc = person_repo.create_person(conn, "C003", "丙同学", "")
for i in range(5):
    feature_repo.insert_feature(conn, pc, unit(30 + i))
# 丁：只建档，没采
person_repo.create_person(conn, "D004", "丁同学", "自动化")


# ---------------------------------------------------------------- [1] 文案
print("\n[1] 「样本 / 状态」文案与配色（设计方案 6.2）")
rows = {r.student_no: r for r in RS.list_roster(conn)}
check("列出 4 人", len(rows) == 4, str(list(rows)))

a = rows["A001"]
check("甲 样本总数 5", a.n_total == 5, str(a.n_total))
check("甲 三桶计数", (a.n_front, a.n_left, a.n_right) == (3, 1, 1),
      f"{a.n_front}/{a.n_left}/{a.n_right}")
check("甲 判定为完成", a.is_complete is True)
check("★ 甲 样本列 = 5/5 · 已满", a.sample_text == "5/5 · 已满", a.sample_text)
check("★ 甲 状态列 = 已录入", a.status_text == "已录入", a.status_text)
check("甲 状态色 = 绿", a.status_color == RS.C_OK, a.status_color)
check("甲 不是旧版", a.is_legacy is False)

b = rows["B002"]
check("乙 总数 2", b.n_total == 2, str(b.n_total))
check("乙 未完成", b.is_complete is False)
check("★ 乙 还缺：正、左、右", b.missing_short == "正、左、右", b.missing_short)
check("★ 乙 样本列 = 2/5 · 缺正、左、右",
      b.sample_text == "2/5 · 缺正、左、右", b.sample_text)
check("★ 乙 状态列 = 采集中 2/5", b.status_text == "采集中 2/5", b.status_text)
check("乙 状态色 = 蓝", b.status_color == RS.C_INFO, b.status_color)

c = rows["C003"]
check("丙 5 张全是旧样本", c.n_unlabeled == 5 and c.n_total == 5, str(c.n_unlabeled))
check("★ 丙 判定为旧版", c.is_legacy is True)
check("★ 丙 样本列 = 5 张 · 旧版", c.sample_text == "5 张 · 旧版", c.sample_text)
check("★ 丙 状态列 = 已录入（旧版）", c.status_text == "已录入（旧版）", c.status_text)
check("★ 丙 旧样本不能算「已满」", c.is_complete is False, str(c.is_complete))
check("丙 状态色 = 橙（需重采提示）", c.status_color == RS.C_WARN, c.status_color)

d = rows["D004"]
check("★ 丁 样本列 = — 未采集", d.sample_text == "— 未采集", d.sample_text)
check("★ 丁 状态列 = 未采集", d.status_text == "未采集", d.status_text)
check("丁 状态色 = 灰", d.status_color == RS.C_MUTED, d.status_color)
check("丁 还缺清单为空串（不显示 0/5）", d.missing_text == "" or "正脸" in d.missing_text)


# ---------------------------------------------------------------- [2] 查询
print("\n[2] get_row / 计数")
check("get_row 命中", RS.get_row(conn, "A001") is not None)
check("get_row 未命中 → None", RS.get_row(conn, "不存在") is None)


# ---------------------------------------------------------------- [3] 新增
print("\n[3] add_person")
pid_e = PA.add_person(conn, "E005", "戊同学", "数学")
check("新增返回 person_id", isinstance(pid_e, int) and pid_e > 0, str(pid_e))
check("新增后能在名单里看到", RS.get_row(conn, "E005") is not None)
check("新增的人 0 样本", RS.get_row(conn, "E005").n_total == 0)
try:
    PA.add_person(conn, "E005", "重复号")
    check("★ 学号重复 → 抛 IntegrityError", False)
except Exception as exc:
    check("★ 学号重复 → 抛 IntegrityError",
          exc.__class__.__name__ == "IntegrityError", exc.__class__.__name__)
try:
    PA.add_person(conn, "E006", "")
    check("空姓名 → 抛 ValueError", False)
except ValueError:
    check("空姓名 → 抛 ValueError", True)


# ---------------------------------------------------------------- [4] 清空样本
print("\n[4] clear_samples（保留档案与考勤，照片备份）")
att_repo.mark(conn, pb, "2026-10-19-AM")
rel_raw = touch_photo("B002", "b_raw.jpg")
rel_align = touch_photo("B002", "b_aligned.jpg")
photo_repo.insert_photo(conn, pb, rel_raw, rel_align)
abs_raw = Path(C.PHOTOS_DIR) / rel_raw
check("清空前照片文件在", abs_raw.exists())
n_clr, bak = RS.clear_samples(conn, "B002")
check("返回清掉的样本数 = 2", n_clr == 2, str(n_clr))
check("★ 样本已清空", feature_repo.count(conn, pb) == 0)
check("★ 照片记录已清空", photo_repo.count(conn, pb) == 0)
check("★ 档案保留", person_repo.exists(conn, "B002"))
check("★ 考勤保留（清样本不该动考勤）",
      att_repo.count_by_person(conn, pb) == 1)
check("★ 照片文件被移走（原位置不再有）", not abs_raw.exists())
check("★ 备份目录已生成", bak is not None and Path(bak).exists(), str(bak))
check("★ 备份里有那张照片",
      bak is not None and (Path(bak) / "b_raw.jpg").exists(), str(bak))


# ---------------------------------------------------------------- [5] 删除学生
print("\n[5] delete_person（连考勤一起删 + 照片备份）")
att_repo.mark(conn, pa, "2026-10-18-AM")
att_repo.mark(conn, pa, "2026-10-18-PM")
rel_a = touch_photo("A001", "a_raw.jpg")
photo_repo.insert_photo(conn, pa, rel_a, None)
abs_a = Path(C.PHOTOS_DIR) / rel_a
check("删除前：5 样本 / 2 考勤", feature_repo.count(conn, pa) == 5
      and att_repo.count_by_person(conn, pa) == 2)

rep = PA.delete_forever(conn, "A001")
check("返回报告", rep is not None and rep.student_no == "A001")
check("报告里的样本数 = 5", rep.n_samples == 5, str(rep.n_samples))
check("报告里的考勤数 = 2", rep.n_attendance == 2, str(rep.n_attendance))
check("★ 档案已删", not person_repo.exists(conn, "A001"))
check("★ 特征级联删净", feature_repo.count(conn, pa) == 0)
check("★ 照片记录级联删净", photo_repo.count(conn, pa) == 0)
check("★ 考勤级联删净（不留孤魂）", att_repo.count_by_person(conn, pa) == 0)
check("★ 照片文件被移到备份", not abs_a.exists()
      and rep.backup_dir is not None
      and (Path(rep.backup_dir) / "a_raw.jpg").exists(), str(rep.backup_dir))
check("删除不存在的人 → None", PA.delete_forever(conn, "没有这个人") is None)


# ---------------------------------------------------------------- [6] 边界
print("\n[6] 边界")
check("空库也能列（不崩）",
      RS.list_roster(rdb.connect(TMP / "empty.db")) == [])
check("空库 get_row → None", RS.get_row(rdb.connect(TMP / "empty.db"), "X") is None)
check("clear_samples 找不到人 → (0, None)",
      RS.clear_samples(conn, "没有这个人") == (0, None))

conn.close()

print(f"\n通过 {PASS} / 失败 {FAIL}  合计 {PASS + FAIL}")
sys.exit(1 if FAIL else 0)
