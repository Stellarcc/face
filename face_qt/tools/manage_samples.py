#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""样本维护工具 —— 清理录入时混进来的「别人的脸」。

背景（问题记录 10）：录入服务曾在换人后仍继续采集，
导致第二个人的脸被存进第一个人的库。代码已修复，但**已录错的脏数据还在库里**，
需要用它清掉。

用法：
    # 1) 列出所有人的样本（只读）
    python tools/manage_samples.py list
    python tools/manage_samples.py list --person 202311615

    # 2) 自动找可疑样本：与「别人」比「自家人」还像的那些（只读）
    python tools/manage_samples.py suspect

    # 3) 预览要删什么（默认 dry-run，不动任何数据）
    python tools/manage_samples.py delete --ids 12,13

    # 4) 真正删除（会先把照片**移动**到 face_data/_deleted/<时间戳>/ 备份）
    python tools/manage_samples.py delete --ids 12,13 --yes

    # 5) 清空某人的全部样本（保留 person 档案，可重新录入）
    python tools/manage_samples.py clear --person 202311615 [--yes]

    # 6) 连档案一起删（级联删掉样本与照片记录）
    python tools/manage_samples.py delete-person --person 202311615 [--yes]

安全约定：
  · 不带 `--yes` 一律只**预览**，绝不改动数据
  · 照片文件是**移动**到备份目录（不是删除），可随时找回
  · DB 记录删除不可撤销 —— 但照片还在，必要时能重建
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402

DB_PATH = Path(C.DB_PATH) if hasattr(C, "DB_PATH") else \
    Path(C.PHOTOS_DIR).parent / "attendance.db"
BACKUP_ROOT = Path(C.PHOTOS_DIR).parent / "_deleted"


# ---------------------------------------------------------------- 基础

def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def persons_of(conn) -> dict:
    return {r["id"]: dict(r) for r in
            conn.execute("SELECT id, student_no, name FROM person ORDER BY id")}


def features_of(conn, person_id: int) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, person_id, feature, quality FROM face_feature "
        "WHERE person_id=? ORDER BY id", (person_id,))]


def photos_of(conn, person_id: int) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, person_id, raw_path, aligned_path FROM face_photo "
        "WHERE person_id=? ORDER BY id", (person_id,))]


def pairs_of(conn, person_id: int) -> list[tuple[dict, dict | None]]:
    """特征与照片**按插入顺序一一对应** —— 入库时两张表同时各插一条。

    返回 [(feature_row, photo_row_or_None), ...]
    """
    fs, ps = features_of(conn, person_id), photos_of(conn, person_id)
    return [(f, (ps[i] if i < len(ps) else None)) for i, f in enumerate(fs)]


def feat_vec(blob) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def abs_photo(rel: str | None) -> Path | None:
    return None if not rel else Path(C.PHOTOS_DIR) / rel


def person_label(p: dict) -> str:
    return f"{p.get('name', '?')}（{p.get('student_no', '?')}）"


def resolve_person(conn, key: str) -> dict | None:
    for p in persons_of(conn).values():
        if p["student_no"] == key or str(p["id"]) == str(key):
            return p
    return None


# ---------------------------------------------------------------- 命令

def cmd_list(conn, args) -> None:
    persons = persons_of(conn)
    only = args.person
    print(f"数据库：{DB_PATH}")
    for pid, p in persons.items():
        if only and not (p["student_no"] == only or str(pid) == str(only)):
            continue
        prs = pairs_of(conn, pid)
        print(f"\n【{person_label(p)}】id={pid}  样本 {len(prs)} 条")
        for f, ph in prs:
            q = f["quality"]
            qtxt = f"{q:.1f}" if isinstance(q, (int, float)) else "-"
            print(f"  feat#{f['id']:<4} quality={qtxt:<6} "
                  f"raw={ph['raw_path'] if ph else '(无照片记录)'}")
    print("\n（只读）")


def cmd_suspect(conn, args) -> None:
    """列出「与别人比自家人还像」的样本 —— 基本等于混进来的别人。"""
    persons = persons_of(conn)
    feats = {pid: features_of(conn, pid) for pid in persons}
    hit = 0
    print("可疑样本（别人最高相似度 > 自家人最高相似度）\n")
    for pid, p in persons.items():
        prs = pairs_of(conn, pid)
        for i, (f, ph) in enumerate(prs):
            v = feat_vec(f["feature"])
            mine = [feat_vec(o["feature"]) for o in feats[pid] if o["id"] != f["id"]]
            s_self = max((float(o @ v) for o in mine), default=None)
            s_other, best = None, None
            for opid, ol in feats.items():
                if opid == pid:
                    continue
                for o in ol:
                    s = float(feat_vec(o["feature"]) @ v)
                    if s_other is None or s > s_other:
                        s_other, best = s, (opid, o["id"])
            if s_other is None:
                continue
            if s_self is None or s_other > s_self:
                hit += 1
                bp = persons.get(best[0], {})
                print(f"  ⚠️ {person_label(p)} feat#{f['id']}"
                      f"  自家={s_self if s_self is None else round(s_self, 3)}"
                      f"  别人={round(s_other, 3)}（{person_label(bp)} feat#{best[1]}）")
                if ph:
                    print(f"       照片: {ph['raw_path']}")
    if not hit:
        print("  ✅ 没有发现明显可疑的样本")
    print(f"\n共 {hit} 条可疑（只读；要删请用 delete --ids ...）")


def _backup_files(records: list[tuple[Path, str]], stamp: str) -> Path | None:
    """把照片移动到备份目录。返回备份目录（无文件则 None）。"""
    moved = []
    for src, sub in records:
        if src is None or not src.exists():
            continue
        dst = BACKUP_ROOT / stamp / sub / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        moved.append(dst)
    return (BACKUP_ROOT / stamp) if moved else None


def cmd_delete(conn, args) -> None:
    ids = [int(x) for x in str(args.ids).split(",") if x.strip()]
    if not ids:
        print("没给 --ids")
        return
    persons = persons_of(conn)

    # 收集：feature_id → (person_id, 顺序下标)
    plan = []
    for pid in persons:
        for idx, (f, ph) in enumerate(pairs_of(conn, pid)):
            if f["id"] in ids:
                plan.append((f, ph, persons[pid]))
    found = {f["id"] for f, _, _ in plan}
    missing = [i for i in ids if i not in found]
    if missing:
        print(f"⚠️ 找不到这些 feature id：{missing}")

    if not plan:
        print("没有可删的样本。")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"将要删除 {len(plan)} 条样本：\n")
    moves = []
    for f, ph, p in plan:
        print(f"  feat#{f['id']}  ← {person_label(p)}")
        if ph:
            print(f"      raw    : {ph['raw_path']}")
            print(f"      aligned: {ph['aligned_path']}")
            for key in ("raw_path", "aligned_path"):
                ap = abs_photo(ph.get(key))
                if ap is not None:
                    moves.append((ap, Path(p["student_no"])))
        else:
            print("      (没有对应照片记录)")

    if not args.yes:
        print(f"\n[DRY-RUN] 未做任何改动。确认无误后加 --yes 执行：")
        print(f"  python tools/manage_samples.py delete --ids {args.ids} --yes")
        return

    bak = _backup_files(moves, stamp)
    with conn:                      # 事务
        for f, ph, _p in plan:
            conn.execute("DELETE FROM face_feature WHERE id=?", (f["id"],))
            if ph:
                conn.execute("DELETE FROM face_photo WHERE id=?", (ph["id"],))
    print(f"\n✅ 已删除 {len(plan)} 条样本。")
    if bak:
        print(f"   照片已备份到：{bak}")
    # 提示剩余（按人去重，同一人删多条时只提示一次）
    seen: set[int] = set()
    for _f, _ph, p in plan:
        if p["id"] in seen:
            continue
        seen.add(p["id"])
        left = len(features_of(conn, p["id"]))
        print(f"   {person_label(p)} 剩余样本：{left}")
        if left < C.Recognize.MAX_SAMPLES:
            print(f"   ↳ 还差 {C.Recognize.MAX_SAMPLES - left} 张到上限，"
                  f"可到「② 录入」用同一学号补录")


def cmd_clear(conn, args) -> None:
    p = resolve_person(conn, args.person)
    if p is None:
        print(f"找不到 person：{args.person}")
        return
    prs = pairs_of(conn, p["id"])
    if not prs:
        print(f"{person_label(p)} 本来就没有样本。")
        return
    if not args.yes:
        print(f"{person_label(p)} 共 {len(prs)} 条样本，全部将被清空（person 档案保留）：")
        for f, ph in prs:
            print(f"  feat#{f['id']}  {ph['raw_path'] if ph else ''}")
        print("\n[DRY-RUN] 加 --yes 执行。")
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    moves = []
    for _f, ph in prs:
        if ph:
            for key in ("raw_path", "aligned_path"):
                ap = abs_photo(ph.get(key))
                if ap is not None:
                    moves.append((ap, Path(p["student_no"])))
    bak = _backup_files(moves, stamp)
    with conn:
        conn.execute("DELETE FROM face_feature WHERE person_id=?", (p["id"],))
        conn.execute("DELETE FROM face_photo WHERE person_id=?", (p["id"],))
    print(f"✅ 已清空 {person_label(p)} 的样本（档案保留）。")
    if bak:
        print(f"   照片已备份到：{bak}")


def cmd_delete_person(conn, args) -> None:
    p = resolve_person(conn, args.person)
    if p is None:
        print(f"找不到 person：{args.person}")
        return
    n = len(features_of(conn, p["id"]))
    if not args.yes:
        print(f"将要删除【{person_label(p)}】整个档案"
              f"（{n} 条样本 + 照片记录 + 考勤记录，照片文件会备份）。")
        print("\n[DRY-RUN] 加 --yes 执行。")
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    moves = []
    for _f, ph in pairs_of(conn, p["id"]):
        if ph:
            for key in ("raw_path", "aligned_path"):
                ap = abs_photo(ph.get(key))
                if ap is not None:
                    moves.append((ap, Path(p["student_no"])))
    bak = _backup_files(moves, stamp)
    with conn:
        conn.execute("DELETE FROM person WHERE id=?", (p["id"],))   # 级联
    print(f"✅ 已删除【{person_label(p)}】及其全部关联数据。")
    if bak:
        print(f"   照片已备份到：{bak}")


# ---------------------------------------------------------------- 入口

def main() -> None:
    ap = argparse.ArgumentParser(description="样本维护（清理混进来的别人的脸）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("list", help="列出样本（只读）")
    p1.add_argument("--person", help="学号或 person id")
    p1.set_defaults(func=cmd_list)

    p2 = sub.add_parser("suspect", help="找出可疑样本（只读）")
    p2.set_defaults(func=cmd_suspect)

    p3 = sub.add_parser("delete", help="按 feature id 删除样本")
    p3.add_argument("--ids", required=True, help="逗号分隔，如 12,13")
    p3.add_argument("--yes", action="store_true", help="真正执行（默认只预览）")
    p3.set_defaults(func=cmd_delete)

    p4 = sub.add_parser("clear", help="清空某人的全部样本（保留档案）")
    p4.add_argument("--person", required=True)
    p4.add_argument("--yes", action="store_true")
    p4.set_defaults(func=cmd_clear)

    p5 = sub.add_parser("delete-person", help="删除某人及其全部关联数据")
    p5.add_argument("--person", required=True)
    p5.add_argument("--yes", action="store_true")
    p5.set_defaults(func=cmd_delete_person)

    args = ap.parse_args()
    conn = connect()
    try:
        args.func(conn, args)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
