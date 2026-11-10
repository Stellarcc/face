"""M4 真机 e2e：用**真实数据库**验证识别链路（只读，不写考勤）。

用途：M4 交付后，确认「用户实际录入的人」能被 matcher 认出。
用库里已存的**对齐照片**重新提特征，再和 gallery 对比 —— 全程只读。

运行：python tools/e2e_m4_real.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2

from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from core.matcher import Matcher
from repository import db as rdb, feature_repo, photo_repo, person_repo
from service.enroll_service import load_image_safe


def main() -> int:
    db = C.DB_PATH
    print(f"=== M4 真机 e2e（只读）===")
    print(f"数据库: {db}")
    if not db.exists():
        print("❌ 数据库不存在 —— 请先跑 tools/init_db.py 并录入样本")
        return 1

    conn = rdb.connect(str(db))
    n_feat = feature_repo.count_all(conn)
    persons = person_repo.list_all(conn, only_active=True)
    print(f"库内：{len(persons)} 个 active 人 / {n_feat} 条特征")
    if n_feat == 0:
        print("❌ 库里没有特征 —— 先到「② 录入」录一个人")
        rdb.close(conn)
        return 1

    for p in persons:
        k = feature_repo.count(conn, p["id"])
        print(f"  · {p['name']}（{p['student_no']}）  {k} 张")

    # ── gallery（走 feature_repo，与生产同路径）─────────────────
    feats, meta = feature_repo.load_gallery(conn)
    m = Matcher(feats, meta)
    print(f"\ngallery：{m.n_features} 行 / {m.n_persons} 人，"
          f"阈值 {m.threshold:.3f}，gap_min {m.gap_min:.2f}")

    # ── 用已存的对齐照片重新提特征 → 与 gallery 比对 ─────────────
    det = FaceDetector()
    rec = FaceRecognizer()
    n_ok = n_bad = 0

    print("\n[逐人自比] 用库里的照片重新提特征，看能否认出本人")
    for p in persons:
        pid = int(p["id"])
        rows = photo_repo.list_photos(conn, pid)
        if not rows:
            print(f"  ⚠️ {p['name']} 没有存照片，跳过")
            continue
        hit = miss = 0
        for row in rows:
            rel = row["aligned_path"] or row["raw_path"]
            path = photo_repo.abs_path(rel)
            if not path or not Path(path).exists():
                continue
            img = load_image_safe(path)
            if img is None or img.size == 0:
                continue
            # 对齐图是 112×112 → 直接提特征；原图 → 先检测再提
            try:
                if img.shape[:2] == (112, 112):
                    feat = rec.feature_from_aligned(img)
                else:
                    fs = det.detect(img)
                    if fs is None or len(fs) == 0:
                        continue
                    feat = rec.feature(img, det.landmarks_of(fs[0]))
            except Exception as exc:
                print(f"    ⚠️ 提特征失败: {exc}")
                continue

            r = m.match(feat)
            if r.matched and r.person_id == pid:
                hit += 1
            else:
                miss += 1
                print(f"    ✗ 未认出本人：matched={r.matched} "
                      f"got={r.name!r} sim={r.similarity:.3f} "
                      f"（阈值 {m.threshold:.3f}）")
        n_ok += hit
        n_bad += miss
        print(f"  {p['name']}: {hit} 认出 / {miss} 未认出")

    print(f"\n合计：{n_ok} 认出 / {n_bad} 未认出")
    if n_bad == 0:
        print("✅ 全部认出本人 —— 识别链路正常")
    else:
        print("⚠️ 有未认出的样本。注意：")
        print("   · 这些照片是**录入当时**的，特征应几乎一致；")
        print("   · 若 sim 明显偏低（<0.5），说明对齐/特征链路有回归；")
        print("   · 若 sim 在阈值附近（0.36~0.45），是阈值定档问题 → M5 解决。")

    # ── 交叉：不同人之间的相似度（类间距离，M5 判据预览）────────
    print("\n[类间距离预览] 不同人两两相似度（M5 判据：应 ≤ 0.30）")
    ids = sorted(set(int(x) for x in m._person_ids))
    if len(ids) >= 2:
        worst = 0.0
        worst_pair = None
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a = m._gallery[m._person_ids == ids[i]]
                b = m._gallery[m._person_ids == ids[j]]
                s = float((a @ b.T).max())
                if s > worst:
                    worst, worst_pair = s, (ids[i], ids[j])
        name_of = {int(p["id"]): p["name"] for p in persons}
        if worst_pair:
            print(f"  最大类间相似度 {worst:.3f} "
                  f"（{name_of.get(worst_pair[0])} vs {name_of.get(worst_pair[1])}）"
                  f"  {'✅ ≤0.30' if worst <= C.Recognize.DIFF_PERSON_MAX else '⚠️ >0.30'}")
    else:
        print("  （库内不足 2 人，无法计算 —— 至少录 2 个人才有意义）")

    rdb.close(conn)
    print("\n完成（未写入任何考勤记录）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
