# -*- coding: utf-8 -*-
"""M3-1 临时自检：数据库层契约。"""
import sys, os, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from repository import db, person_repo, feature_repo, photo_repo, attendance_repo
from core import config as C

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {extra}")

print("=== M3-1 数据库层自检 ===")

# 用临时库，不碰真实 attendance.db
tmp = Path(tempfile.mkdtemp()) / "t.db"
conn = db.connect(tmp)

print("\n[1] 连接与 PRAGMA")
check("建库", tmp.exists())
check("4 张表", set(db.table_names(conn)) == {"person","face_feature","face_photo","attendance"},
      str(db.table_names(conn)))
check("journal_mode=wal", db.journal_mode(conn) == "wal", db.journal_mode(conn))
check("foreign_keys=ON", db.foreign_keys_on(conn))

print("\n[2] person_repo")
check("不存在时 exists=False", person_repo.exists(conn, "2024001") is False)
pid = person_repo.create_person(conn, "2024001", "张三", "计算机")
check("create 返回 id>0", pid > 0, str(pid))
check("exists=True", person_repo.exists(conn, "2024001"))
row = person_repo.get_by_student_no(conn, "2024001")
check("取回姓名", row["name"] == "张三")
check("created_at 非空", bool(row["created_at"]))
try:
    person_repo.create_person(conn, "2024001", "李四")
    check("重复学号抛 IntegrityError", False, "没抛")
except Exception as e:
    check("重复学号抛 IntegrityError", type(e).__name__ == "IntegrityError", type(e).__name__)
pid2, created = person_repo.get_or_create(conn, "2024001", "张三")
check("get_or_create 复用", pid2 == pid and created is False, f"{pid2},{created}")
pid3, created3 = person_repo.get_or_create(conn, "2024002", "王五")
check("get_or_create 新建", created3 is True and pid3 != pid)

print("\n[3] feature_repo 序列化（A3-4）")
feat = np.arange(C.Recognize.FEATURE_DIM, dtype=np.float32) / 100.0
feat = feat / np.linalg.norm(feat)
fid = feature_repo.insert_feature(conn, pid, feat, quality=88.5)
check("insert 返回 id", fid > 0)
back = feature_repo.list_features(conn, pid)[0]
check("长度 128", back.shape == (C.Recognize.FEATURE_DIM,), str(back.shape))
check("dtype float32", back.dtype == np.float32, str(back.dtype))
check("数值完全一致", np.array_equal(back, feat.astype(np.float32)))
check("L2 范数 ≈ 1", abs(float(np.linalg.norm(back)) - 1.0) < 1e-6, str(np.linalg.norm(back)))
check("count=1", feature_repo.count(conn, pid) == 1)
try:
    feature_repo.insert_feature(conn, pid, np.zeros(64, dtype=np.float32))
    check("维度不对抛 ValueError", False, "没抛")
except ValueError:
    check("维度不对抛 ValueError", True)

print("\n[4] BLOB 是 512 字节（128×4）")
raw = conn.execute("SELECT feature FROM face_feature WHERE id=?", (fid,)).fetchone()["feature"]
check("BLOB 长度 512", len(raw) == 512, str(len(raw)))
check("typeof 是 blob", conn.execute(
    "SELECT typeof(feature) t FROM face_feature WHERE id=?", (fid,)).fetchone()["t"] == "blob")

print("\n[5] photo_repo 相对路径")
rel = photo_repo.norm_rel_path(C.PHOTOS_DIR / "2024001" / "a_1.jpg")
check("绝对→相对", rel == "2024001/a_1.jpg", str(rel))
check("反斜杠归一", "\\" not in (photo_repo.norm_rel_path(r"x\y\z.jpg") or ""))
prow = photo_repo.insert_photo(conn, pid, C.PHOTOS_DIR/"2024001"/"a_raw.jpg",
                               C.PHOTOS_DIR/"2024001"/"a_aligned.jpg")
check("插入照片", prow > 0)
check("存的是相对路径", photo_repo.latest_aligned(conn, pid) == "2024001/a_aligned.jpg",
      str(photo_repo.latest_aligned(conn, pid)))
ap = photo_repo.abs_path("2024001/a_aligned.jpg")
check("相对→绝对可用", str(ap).replace("\\","/").endswith("face_data/photos/2024001/a_aligned.jpg"), str(ap))

print("\n[6] attendance_repo 唯一约束")
aid, ins = attendance_repo.mark(conn, pid, "2026-10-14_上午", similarity=0.71)
check("首次插入", ins is True and aid > 0)
aid2, ins2 = attendance_repo.mark(conn, pid, "2026-10-14_上午", similarity=0.99)
check("重复同 session 不新增", ins2 is False, str(ins2))
check("返回已存在行 id", aid2 == aid, f"{aid},{aid2}")
check("session 计数=1", attendance_repo.count_session(conn, "2026-10-14_上午") == 1)
check("has_marked=True", attendance_repo.has_marked(conn, pid, "2026-10-14_上午"))
aid3, ins3 = attendance_repo.mark(conn, pid, "2026-10-14_下午")
check("换 session 可插入", ins3 is True and aid3 != aid)

print("\n[7] 级联删除（依赖 foreign_keys=ON）")
check("删前特征=1 照片=1 出勤=2",
      feature_repo.count(conn, pid) == 1
      and photo_repo.count(conn, pid) == 1
      and attendance_repo.count_session(conn,"2026-10-14_上午") == 1)
person_repo.delete_person(conn, "2024001")
check("删人后特征清空", feature_repo.count(conn, pid) == 0)
check("删人后照片清空", photo_repo.count(conn, pid) == 0)
check("删人后出勤清空", attendance_repo.count_session(conn, "2026-10-14_上午") == 0)
check("另一人不受影响", person_repo.exists(conn, "2024002"))

print("\n[8] gallery")
feat2 = np.random.rand(C.Recognize.FEATURE_DIM).astype(np.float32)
feat2 /= np.linalg.norm(feat2)
feature_repo.insert_feature(conn, pid3, feat2)
gal, meta = feature_repo.load_gallery(conn)
check("gallery 形状 (1,128)", gal.shape == (1, C.Recognize.FEATURE_DIM), str(gal.shape))
check("meta 带姓名", meta[0]["name"] == "王五")
check("gallery dtype float32", gal.dtype == np.float32)
c2 = db.connect(":memory:")
g0, m0 = feature_repo.load_gallery(c2)
check("空库返回 (0,128)", g0.shape == (0, C.Recognize.FEATURE_DIM), str(g0.shape))
db.close(c2)

print("\n[9] 新连接 PRAGMA 必重设")
conn3 = db.connect(tmp)          # 另一条连接，看 foreign_keys 有没有掉
check("新连接 foreign_keys=ON", db.foreign_keys_on(conn3))
check("新连接 row_factory", conn3.execute("SELECT 1 AS x").fetchone()["x"] == 1)
db.close(conn3)

print("\n[10] transaction 回滚")
n_before = person_repo.get_by_student_no(conn, "2024002") is not None
try:
    with db.transaction(conn):
        person_repo.create_person(conn, "2024003", "赵六", commit=False)
        raise RuntimeError("boom")
except RuntimeError:
    pass
n_after = person_repo.get_by_student_no(conn, "2024003")
check("异常回滚不留数据", n_after is None, str(n_after))

db.close(conn)
print(f"\n{'='*46}\n通过 {PASS} / 失败 {FAIL} / 合计 {PASS+FAIL}")
sys.exit(1 if FAIL else 0)
