"""可分性体检（M5 第一步）—— **只读**诊断：不改任何配置、不写库。

为什么需要它：
    M5 的完整目标是「定阈值」，但定档前必须先回答一个更基本的问题 ——
    **这套「画质 + SFace 特征」到底可分不可分？**
    本脚本只输出数据与结论，不替你改 config；先见分晓，再决定投入多少。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
最重要的两个数字
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    lo = 不同人**最大**相似度  → 阈值**必须 > lo**，否则一定把陌生人认成某人（误识）
    hi = 同人**最小**相似度    → 阈值**必须 < hi**，否则一定拒掉真人（拒识）

    · lo < hi → 存在安全区间 [lo, hi]，建议阈值取区间内偏下（宁可拒识不可误识）
    · lo ≥ hi → **区间为空 = 不可分** —— 这套组合不行，得补样本或换特征模型

判据（设计方案 6.4）：不同人 ≤ 0.30、同人 ≥ 0.85、间隔 ≥ 0.25。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
★ 样本量警告（务必读）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
同一批录入的 5 张样本高度相关（同光照 / 同姿态 / 同时间），由此得到的
「同人分布」是**偏乐观**的 —— 它接近"同一张脸的自相似"，不是真实分布。
要得出可信结论，必须补**跨天 / 跨光照 / 跨姿态**的新样本，用下面的
`--extra` 加进来。样本越少，本脚本的结论越只能当"提示"，不能当"定档依据"。

用法：
    python tools/check_separability.py
    python tools/check_separability.py --extra D:\\face\\face_data\\extra
        目录结构：extra/<学号 或 姓名>/xxxx.jpg（可放多张、可跨天拍）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core import config as C
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from repository import db as rdb, feature_repo, person_repo
from service.enroll_service import load_image_safe

IMG_SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ================================================================
# 小工具
# ================================================================
def describe(arr: np.ndarray) -> dict:
    """一组相似度的分位数。空数组返回全 nan。"""
    if arr is None or arr.size == 0:
        return {k: float("nan") for k in ("n", "min", "p10", "median", "p90", "max")}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "p10": float(np.percentile(a, 10)),
        "median": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }


def fmt(d: dict) -> str:
    if not d["n"]:
        return "（无样本）"
    return (f"n={d['n']:<4d} 最小 {d['min']:.3f}  P10 {d['p10']:.3f}  "
            f"中位 {d['median']:.3f}  P90 {d['p90']:.3f}  最大 {d['max']:.3f}")


def load_extra(dirpath: Path, det, rec, persons) -> list[tuple[int, np.ndarray, str]]:
    """把目录下的新拍照片提成特征，返回 [(person_id, feat, tag)]。"""
    key_to_pid: dict[str, int] = {}
    for p in persons:
        key_to_pid[str(p["student_no"]).strip()] = int(p["id"])
        key_to_pid[str(p["name"]).strip()] = int(p["id"])

    out: list[tuple[int, np.ndarray, str]] = []
    if not dirpath.exists():
        print(f"⚠️ --extra 目录不存在：{dirpath}")
        return out

    for sub in sorted(dirpath.iterdir()):
        if not sub.is_dir():
            continue
        pid = key_to_pid.get(sub.name.strip())
        if pid is None:
            print(f"  ⚠️ 跳过 {sub.name}/ —— 库里没有学号/姓名等于「{sub.name}」的人")
            continue
        n_ok = n_bad = 0
        for img_path in sorted(sub.iterdir()):
            if img_path.suffix.lower() not in IMG_SUFFIX:
                continue
            img = load_image_safe(img_path)
            if img is None or img.size == 0:
                n_bad += 1
                continue
            try:
                if img.shape[:2] == (112, 112):
                    feat = rec.feature_from_aligned(img)
                else:
                    fs = det.detect(img)
                    if fs is None or len(fs) == 0:
                        n_bad += 1
                        continue
                    feat = rec.feature(img, det.landmarks_of(fs[0]))
            except Exception:
                n_bad += 1
                continue
            out.append((pid, feat, f"{sub.name}/{img_path.name}"))
            n_ok += 1
        print(f"  · {sub.name}/ ：提特征成功 {n_ok} 张"
              + (f"，失败 {n_bad} 张" if n_bad else ""))
    return out


def load_strangers(dirpath: Path, det, rec) -> list[tuple[np.ndarray, str]]:
    """把「**不在库里**的人」的照片提成特征 —— 用来量真实误识率。

    ★ 为什么必须有这一项：
      "不同人两两相似度"和"留一法"用的都是**库内人**，
      它们只能测出「把 A 认成 B」，**测不出「把陌生人放进来」**。
      而后者才是生产里最要命的（陌生人冒名打卡）。
    """
    out: list[tuple[np.ndarray, str]] = []
    if not dirpath.exists():
        print(f"⚠️ --stranger 目录不存在：{dirpath}")
        return out
    for img_path in sorted(dirpath.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_SUFFIX:
            continue
        img = load_image_safe(img_path)
        if img is None or img.size == 0:
            continue
        try:
            if img.shape[:2] == (112, 112):
                feat = rec.feature_from_aligned(img)
            else:
                fs = det.detect(img)
                if fs is None or len(fs) == 0:
                    continue
                feat = rec.feature(img, det.landmarks_of(fs[0]))
        except Exception:
            continue
        out.append((feat, img_path.name))
    return out


def loo_1n(S: np.ndarray, P: np.ndarray, th: float) -> tuple[int, int, int]:
    """留一法 1:N 模拟：每行当 query 去认剩下的人。

    返回 (认出本人 correct, 拒识 reject, 误识 false_accept)。
    比"两两相似度"更贴近生产：它真的走了一遍「按人聚合 → 取 top1 → 比阈值」。
    """
    N = S.shape[0]
    correct = reject = false_accept = 0
    for i in range(N):
        row = S[i].copy()
        row[i] = -1.0                       # 排除自己
        best: dict[int, float] = {}
        for j in range(N):
            if j == i:
                continue
            p = int(P[j])
            if p not in best or row[j] > best[p]:
                best[p] = float(row[j])
        if not best:
            continue
        top_pid = max(best, key=lambda k: best[k])
        top_sim = best[top_pid]
        if top_sim < th:
            reject += 1
        elif top_pid == int(P[i]):
            correct += 1
        else:
            false_accept += 1
    return correct, reject, false_accept


# ================================================================
# 主流程
# ================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="可分性体检（只读）")
    ap.add_argument("--extra", type=str, default="",
                    help="额外照片目录：<学号或姓名>/xxx.jpg（库内某人的跨天/跨光照新样本）")
    ap.add_argument("--stranger", type=str, default="",
                    help="陌生人照片目录（**不在库里**的人，平铺即可）—— 量真实误识率")
    args = ap.parse_args()

    db = C.DB_PATH
    print("=== 可分性体检（M5 第一步 · 只读）===")
    print(f"数据库: {db}")
    if not db.exists():
        print("❌ 数据库不存在 —— 先跑 tools/init_db.py 并录入样本")
        return 1

    conn = rdb.connect(str(db))
    persons = person_repo.list_all(conn, only_active=True)
    feats, meta = feature_repo.load_gallery(conn)
    n_db = 0 if feats is None else len(feats)
    print(f"库内：{len(persons)} 个 active 人 / {n_db} 条特征（阈值 {C.Recognize.THRESHOLD:.3f}）")
    for p in persons:
        print(f"  · {p['name']}（{p['student_no']}）  {feature_repo.count(conn, p['id'])} 张")

    if n_db == 0:
        print("❌ 库里没有特征 —— 先录一个人")
        rdb.close(conn)
        return 1

    # ── 组装样本表 ────────────────────────────────────────────
    P = [int(x) for x in meta_pids(meta)]
    F = [np.asarray(f, dtype=np.float32).reshape(-1) for f in feats]
    tag = ["库内"] * len(F)

    det = rec = None
    if args.extra or args.stranger:
        det = FaceDetector()
        rec = FaceRecognizer()

    n_extra = 0
    if args.extra:
        print(f"\n[附加样本] 从 {args.extra} 读取库内某人的新样本（跨天/跨光照）")
        extra = load_extra(Path(args.extra), det, rec, persons)
        n_extra = len(extra)
        for pid, feat, t in extra:
            P.append(int(pid))
            F.append(feat)
            tag.append(t)
        print(f"  合计加入 {n_extra} 条附加样本")

    strangers: list[tuple[np.ndarray, str]] = []
    if args.stranger:
        print(f"\n[陌生人样本] 从 {args.stranger} 读取（**不在库里**的人）")
        strangers = load_strangers(Path(args.stranger), det, rec)
        print(f"  合计 {len(strangers)} 张（只用于评估误识率，不进 gallery）")

    N = len(F)
    if N < 4:
        print("\n⚠️ 样本太少（< 4 条），结论仅供参考 —— 建议先补样本。")
    Fm = np.stack(F).astype(np.float32)
    Pv = np.asarray(P, dtype=np.int64)
    # 特征已是 L2 单位向量 → 点积即余弦相似度
    S = Fm @ Fm.T

    iu = np.triu_indices(N, 1)
    pair = S[iu]
    same = Pv[iu[0]] == Pv[iu[1]]
    intra = pair[same]
    inter = pair[~same]

    n_persons = len(set(P))

    # ── [1] 同人分布 ─────────────────────────────────────────
    print("\n[1] 同人相似度（越大越好；判据 ≥ 0.85 / 跨姿态 ≥ 0.50）")
    d_intra = describe(intra)
    print("   ", fmt(d_intra))
    if intra.size:
        lo_i = intra.argmin()
        i_idx, j_idx = iu[0][same][lo_i], iu[1][same][lo_i]
        print(f"    最差的同人一对：{tag[i_idx]} ↔ {tag[j_idx]}  "
              f"相似度 {intra.min():.3f}")

    # ── [2] 不同人分布 ───────────────────────────────────────
    print("\n[2] 不同人相似度（越小越好；判据 ≤ 0.30）")
    d_inter = describe(inter)
    print("   ", fmt(d_inter))
    if inter.size:
        hi_i = inter.argmax()
        i_idx, j_idx = iu[0][~same][hi_i], iu[1][~same][hi_i]
        name_of = {int(m["person_id"]): str(m.get("name", "")) for m in meta}
        print(f"    最像的不同人一对：{name_of.get(int(Pv[i_idx]), tag[i_idx])} ↔ "
              f"{name_of.get(int(Pv[j_idx]), tag[j_idx])}  相似度 {inter.max():.3f}")

    # ── [3] 可分区间（本脚本的核心结论）──────────────────────
    print("\n[3] ★ 可分区间")
    if intra.size and inter.size:
        lo, hi = d_inter["max"], d_intra["min"]
        margin = hi - lo
        print(f"    lo = 不同人最大 = {lo:.3f}   （阈值必须 > 它）")
        print(f"    hi = 同人最小   = {hi:.3f}   （阈值必须 < 它）")
        if lo < hi:
            sug = lo + (hi - lo) * 0.35      # 偏下：宁可拒识，不可误识
            print(f"    可分间隔 = {margin:.3f}   "
                  f"{'✅ ≥0.25' if margin >= C.Recognize.SEPARABILITY_MIN else '⚠️ <0.25（偏窄）'}")
            print(f"    → 安全区间 [{lo:.3f}, {hi:.3f}]，建议阈值 ≈ {sug:.3f}"
                  f"（当前 {C.Recognize.THRESHOLD:.3f}）")
            if C.Recognize.THRESHOLD <= lo:
                print(f"    ⚠️⚠️ 当前阈值 {C.Recognize.THRESHOLD:.3f} ≤ lo —— "
                      f"**存在误识风险**（不同人会互相认成）")
        else:
            print(f"    ❌ 间隔 = {margin:.3f} ≤ 0 → **区间为空：这套组合不可分**")
            print("       → 不是调阈值能解决的，必须：补跨光照/跨姿态样本，"
                  "或换特征模型（ArcFace 512 维）")
    else:
        print("    （同人或不同人样本不足，无法计算 —— 至少要 2 个人、每人 2 张）")

    # ── [4] 留一法 1:N 模拟 ──────────────────────────────────
    print("\n[4] 留一法 1:N 模拟（比两两相似度更贴近生产）")
    print(f"    {'阈值':>7}  {'认出本人':>8}  {'拒识':>6}  {'误识':>6}")
    for th in (C.Recognize.THRESHOLD, 0.40, 0.45, 0.50, 0.55, 0.60):
        c, rj, fa = loo_1n(S, Pv, th)
        mark = " ← 当前" if abs(th - C.Recognize.THRESHOLD) < 1e-9 else ""
        print(f"    {th:>7.3f}  {c:>8d}  {rj:>6d}  {fa:>6d}{mark}")
    print("    （认不出本人 = 拒识；认成别人 = 误识。误识是硬伤，优先消掉）")

    # ── [4b] 陌生人放行率（真实误识率）───────────────────────
    if strangers:
        print("\n[4b] ★ 陌生人放行率（生产里最要命的一项 —— 冒名打卡）")
        scored = [(float((Fm @ np.asarray(f, np.float32)).max()), nm)
                  for f, nm in strangers]
        worst_s, worst_name = max(scored, key=lambda t: t[0])
        print(f"    陌生人 {len(strangers)} 张；最像的一位：{worst_name}"
              f"（最高相似度 {worst_s:.3f}）")
        print(f"    {'阈值':>7}  {'放行':>6}  {'放行率':>7}")
        for th in (C.Recognize.THRESHOLD, 0.40, 0.45, 0.50, 0.55, 0.60):
            acc = sum(1 for s, _ in scored if s >= th)
            mark = " ← 当前" if abs(th - C.Recognize.THRESHOLD) < 1e-9 else ""
            print(f"    {th:>7.3f}  {acc:>6d}  {acc / len(scored):>6.1%}{mark}")
        print("    （放行 = 陌生人被当成本库某人 → 阈值必须设在「放行率为 0」之上）")
    elif args.stranger:
        print("\n[4b] ⚠️ --stranger 目录里没有能提出特征的图片")

    # ── [5] EER 扫描 ─────────────────────────────────────────
    if intra.size and inter.size:
        print("\n[5] 阈值扫描（找 FMR ≈ FNMR 的等错误率点）")
        best_th, best_gap = None, 9.9
        for th in np.arange(0.20, 0.81, 0.01):
            fmr = float((inter >= th).mean())
            fnmr = float((intra < th).mean())
            if abs(fmr - fnmr) < best_gap:
                best_gap, best_th = abs(fmr - fnmr), float(th)
                best_pair = (fmr, fnmr)
        if best_th is not None:
            print(f"    EER ≈ {best_th:.2f}  "
                  f"（该点 误识率 {best_pair[0]:.1%} / 拒识率 {best_pair[1]:.1%}）")
            print("    ★ 样本越少，EER 越不可信 —— 它只是「这两堆数最接近的地方」。")

    # ── [6] 结论 ────────────────────────────────────────────
    print("\n[6] 结论")
    if n_persons < 2:
        print("  · 库内不足 2 人，无法评估类间可分性 → 先录第 2 个人")
    if intra.size and inter.size:
        lo, hi = d_inter["max"], d_intra["min"]
        if lo < hi:
            print(f"  · ✅ 可分区间存在 [{lo:.3f}, {hi:.3f}]，间隔 {hi - lo:.3f}"
                  f" —— 可以定档；建议阈值 ≈ {lo + (hi - lo) * 0.35:.3f}")
        else:
            print("  · ❌ 类间与类内重叠 → 不可分：优先补样本 / 换模型，别急着定档")
    if n_extra == 0:
        print("  · ⚠️ 没有附加样本：同人分布来自**同一批录入**，偏乐观；")
        print("    补跨天/跨光照新样本（--extra）后结论才算数")
    if not strangers:
        print("  · ⚠️ 没跑 --stranger：**测不出「陌生人被放进来」**。")
        if intra.size and inter.size and C.Recognize.THRESHOLD <= d_inter["max"]:
            print(f"    而当前阈值 {C.Recognize.THRESHOLD:.3f} 已 ≤ 不同人最大 "
                  f"{d_inter['max']:.3f} —— 强烈建议补一组陌生人照片再评估")

    rdb.close(conn)
    print("\n完成（未写库、未改配置）")
    return 0


def meta_pids(meta) -> list:
    return [int(m["person_id"]) for m in meta]


if __name__ == "__main__":
    sys.exit(main())
