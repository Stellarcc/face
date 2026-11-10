"""阈值定档（M5）：在**真实库**上扫阈值，输出「零误识且尽量不拒识」的安全区间。

为什么不能拍脑袋定一个 0.45：
    1:N 的错误率随库规模上升，且"同人/不同人"的分布是**数据决定的**，
    不是理论值。唯一可靠的办法是在自己的库上跑一遍。

评估方法（★ 关键：不是 1:1 配对，是 leave-one-out 的 1:N）：
    对每一个样本 i：
        · 取 i 当 query，gallery = 全部样本 **去掉 i 自己**
        · 按人聚合取 top1（与线上 matcher 完全同语义）
        · top1_sim >= t 且 top1 是本人  → TP（认出）
        · top1_sim >= t 且 top1 是别人  → **FP（误识，最要命）**
        · top1_sim <  t                 → FN（拒识，用户抱怨"识别不出来"）

★ 两个已知偏差，看结论时必须一起看：
    ① **同人分布偏乐观**：库里的 5 张是同一天、同一次录入采的，
       gallery 里剩的 4 张与 query 高度同源 → 同人相似度被抬高。
       真实跨天识别会低不少，所以"同人最小相似度"这条线要留余量。
    ② **测不出"陌生人放行"**：库里没有陌生人，FP 只覆盖"库内 A 认成 B"，
       不覆盖"库外人被认成某人"。后者要 `--stranger DIR` 补（另见 check_separability.py）。

用法：
    python tools/calibrate_threshold.py                # 扫全区间，给推荐值
    python tools/calibrate_threshold.py --at 0.45      # 只看某个阈值的表现
    python tools/calibrate_threshold.py --extra DIR    # 加入跨天新样本再扫
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from core.matcher import Matcher  # noqa: E402
from repository import db as rdb  # noqa: E402


# ================================================================
# 数据
# ================================================================
def load_features(conn) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """读全部**启用中**的人的特征。返回 (F, P, meta)。"""
    rows = conn.execute(
        "SELECT f.person_id AS pid, p.name AS name, p.student_no AS sno, "
        "       f.feature AS feat "
        "FROM face_feature f JOIN person p ON p.id = f.person_id "
        "WHERE p.face_status = 'active' "
        "ORDER BY f.person_id, f.id"
    ).fetchall()
    if not rows:
        return (np.zeros((0, C.Recognize.FEATURE_DIM), np.float32),
                np.zeros((0,), np.int64), [])
    F = np.stack([np.frombuffer(r["feat"], dtype=np.float32).copy() for r in rows])
    F = np.ascontiguousarray(F.astype(np.float32))
    # 再归一化一次（库里存的已经是单位向量，这里防御式处理）
    norms = np.linalg.norm(F, axis=1, keepdims=True)
    F = F / np.maximum(norms, 1e-12)
    P = np.asarray([int(r["pid"]) for r in rows], dtype=np.int64)
    meta = [{"person_id": int(r["pid"]), "name": r["name"] or "",
             "student_no": r["sno"] or ""} for r in rows]
    return F, P, meta


# ================================================================
# 评估
# ================================================================
def evaluate_at(F: np.ndarray, P: np.ndarray, t: float) -> dict:
    """leave-one-out 的 1:N 评估。返回统计 + 每个 query 的明细。"""
    n = F.shape[0]
    tp = fp = fn = 0
    cases: list[dict] = []

    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        sims = F[mask] @ F[i]
        pids = P[mask]

        # 与线上 matcher 同语义：先按人聚合（每人留最高），再取 top1/top2
        best: dict[int, float] = {}
        for s, p in zip(sims.tolist(), pids.tolist()):
            if p not in best or s > best[p]:
                best[p] = s
        order = sorted(best.items(), key=lambda kv: -kv[1])
        top1_pid, top1_sim = order[0]
        top2_sim = order[1][1] if len(order) > 1 else 0.0
        gap = float(top1_sim - top2_sim)
        true_pid = int(P[i])

        if top1_sim < t:
            outcome = "FN"
            fn += 1
        elif top1_pid == true_pid:
            outcome = "TP"
            tp += 1
        else:
            outcome = "FP"
            fp += 1

        if outcome != "TP":
            cases.append({
                "outcome": outcome, "true_pid": true_pid,
                "top1_pid": int(top1_pid), "top1_sim": float(top1_sim),
                "gap": gap,
            })

    return {"t": t, "tp": tp, "fp": fp, "fn": fn, "n": n,
            "tpr": tp / n if n else 0.0,
            "fpr": fp / n if n else 0.0,
            "fnr": fn / n if n else 0.0,
            "cases": cases}


def sweep(F, P, t_min=0.30, t_max=0.72, step=0.005) -> list[dict]:
    return [evaluate_at(F, P, float(t))
            for t in np.arange(t_min, t_max + 1e-9, step)]


# ================================================================
# 主流程
# ================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="阈值定档（只读）")
    ap.add_argument("--at", type=float, default=None,
                    help="只看指定阈值的表现（例如 --at 0.45）")
    ap.add_argument("--db", type=str, default="", help="库路径（默认 C.DB_PATH）")
    args = ap.parse_args()

    conn = rdb.connect(args.db or None, ensure_schema=False)
    F, P, meta = load_features(conn)
    conn.close()

    n = F.shape[0]
    n_person = len(set(P.tolist()))
    print("=" * 62)
    print("阈值定档（leave-one-out 的 1:N 评估）")
    print("=" * 62)
    print(f"库：{C.DB_PATH if not args.db else args.db}")
    print(f"样本：{n} 行 / {n_person} 人")
    print(f"当前阈值 THRESHOLD = {C.Recognize.THRESHOLD}  "
          f"GAP_MIN = {C.Recognize.GAP_MIN}")

    if n_person < 2:
        print("\n⚠️ 库里不足 2 人，无法评估类间误识 → 先再录一个人")
        return 0
    if n < 6:
        print("\n⚠️ 样本太少，结论仅供参考")

    # ── 逐阈值扫描 ────────────────────────────────────────────
    rows = sweep(F, P)

    # 零误识区间的下界：第一个 fp==0 的阈值
    t_lo = None
    for r in rows:
        if r["fp"] == 0:
            t_lo = r["t"]
            break
    # 开始出现拒识的阈值：第一个 fn>0
    t_fn = None
    for r in rows:
        if r["fn"] > 0:
            t_fn = r["t"]
            break
    t_hi = (t_fn - 0.005) if t_fn is not None else rows[-1]["t"]

    print("\n[1] 扫描结果（只看关键时刻）")
    print(f"  {'阈值':>6}  {'认出':>5}  {'误识':>5}  {'拒识':>5}   说明")
    shown = set()
    for r in rows:
        key = (r["fp"] == 0, r["fn"] == 0)
        must_show = (r["t"] in (0.363, 0.40, 0.45, 0.50, 0.55)
                     or r["t"] == t_lo or (t_fn is not None and r["t"] == t_fn))
        if must_show and r["t"] not in shown:
            shown.add(r["t"])
            tag = ""
            if r["fp"] == 0 and r["fn"] == 0:
                tag = "← 零误识且全通过"
            elif r["fp"] > 0:
                tag = f"⚠️ 有 {r['fp']} 个误识"
            elif r["fn"] > 0:
                tag = f"⚠️ 有 {r['fn']} 个拒识"
            print(f"  {r['t']:6.3f}  {r['tp']:5d}  {r['fp']:5d}  {r['fn']:5d}   {tag}")

    # ── 安全区间 ──────────────────────────────────────────────
    print("\n[2] 安全区间")
    if t_lo is None:
        print("  ❌ 整个扫描区间内都有误识 → 类间相似度过高，光调阈值救不了")
        print("     处置：补更多样本 / 换更强特征模型（ArcFace 512 维）/ 加人工确认")
        return 1

    print(f"  零误识下界（往上就不再误识）= {t_lo:.3f}")
    if t_fn is None:
        print(f"  扫描到 {rows[-1]['t']:.2f} 仍未出现拒识 → 上界 ≥ {rows[-1]['t']:.3f}")
        t_hi = rows[-1]["t"]
    else:
        print(f"  开始拒识的点             = {t_fn:.3f}（同人最小相似度就在这附近）")

    if t_hi <= t_lo:
        print("  ❌ 区间为空：提高阈值到不误识时已经开始拒识 → 可分性不足")
        return 1

    print(f"  → 安全区间 [{t_lo:.3f}, {t_hi:.3f}]，宽度 {t_hi - t_lo:.3f}")

    # 推荐值：取区间中点 —— 离两端都留余量
    rec = (t_lo + t_hi) / 2
    print(f"  → 推荐阈值 ≈ {rec:.3f}（区间中点，两端各留 "
          f"{rec - t_lo:.3f} / {t_hi - rec:.3f} 余量）")

    cur = C.Recognize.THRESHOLD
    if cur < t_lo:
        print(f"\n  ⚠️ 当前 {cur:.3f} **低于**零误识下界 {t_lo:.3f}"
              f" → 存在误识风险（差 {t_lo - cur:.3f}）")
    elif cur > t_hi:
        print(f"\n  ⚠️ 当前 {cur:.3f} **高于**上界 {t_hi:.3f} → 会拒识真人")
    else:
        print(f"\n  ✅ 当前 {cur:.3f} 在安全区间内")

    # ── 指定阈值详情 ──────────────────────────────────────────
    if args.at is not None:
        r = evaluate_at(F, P, args.at)
        print(f"\n[3] 在阈值 {args.at:.3f} 下的明细")
        print(f"  认出 {r['tp']} / 误识 {r['fp']} / 拒识 {r['fn']}  "
              f"（TPR {r['tpr']:.1%}）")
        if not r["cases"]:
            print("  ✅ 全部正确认出")
        by_pid = {m["person_id"]: m["name"] for m in meta}
        for c in r["cases"]:
            tag = "拒识" if c["outcome"] == "FN" else "误识"
            print(f"  · [{tag}] 本人 {by_pid.get(c['true_pid'], c['true_pid'])} "
                  f"→ top1 {by_pid.get(c['top1_pid'], c['top1_pid'])} "
                  f"sim={c['top1_sim']:.3f} gap={c['gap']:.3f}")

    # ── gap 能否兜底 ──────────────────────────────────────────
    print("\n[4] gap 机制（top1-top2 < GAP_MIN 判为相似脸）")
    r_lo = evaluate_at(F, P, t_lo)
    fps = [c for c in r_lo["cases"] if c["outcome"] == "FP"]
    if not fps:
        print("  在零误识下界处没有误识 → gap 不需要兜底")
    else:
        gaps = [c["gap"] for c in fps]
        print(f"  误识样本的 gap：{['%.3f' % g for g in gaps]}")
        can_catch = sum(1 for g in gaps if g < C.Recognize.GAP_MIN)
        print(f"  其中 gap < {C.Recognize.GAP_MIN} 的 {can_catch}/{len(gaps)} 个"
              " 能被相似脸分支拦下")

    # ── 结论与提醒 ────────────────────────────────────────────
    print("\n[5] 结论")
    print(f"  · 建议阈值 {rec:.3f}（当前 {cur:.3f}）")
    print("  · ⚠️ 同人分布来自**同一批录入**，跨天/跨光会下降 → "
          "实际识别率比这里低，需要跨天样本复核")
    print("  · ⚠️ 库里没有**陌生人**，本脚本测不出「库外人被放行」"
          "（那才是生产里最危险的）")
    print("  · 人越多类间最大相似度越高 → 每加一批人应重跑本脚本")
    return 0


if __name__ == "__main__":
    sys.exit(main())
