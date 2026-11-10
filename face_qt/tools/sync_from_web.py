"""从 Web 管理端同步学生名单（students → person）。

为什么要有这个：Web 端是「名单的源头」（教务给表、辅导员在后台增删改），
桌面识别引擎只关心「这些人里谁录了脸」。两边本来是人工对，漏一个人就意味着
他站在镜头前永远认不出来 —— 而且是那种「人明明在名单里」的沉默失败。

用法：
    python tools/sync_from_web.py                       # 预览（默认 Web 库），不写库
    python tools/sync_from_web.py --yes                 # 真的写入（只加新人）
    python tools/sync_from_web.py --yes --update        # 已存在的也刷新姓名/班级/专业/电话
    python tools/sync_from_web.py --web-db "D:\\x\\db.sqlite" --yes

★ 默认只预览：批量写库不该「回车就执行」。
★ 只读打开 Web 库：这个脚本**没有能力**改坏另一个系统的主库。

不会做的事（刻意）：
    · 不同步删除 —— Web 端删了学生，本地的脸和打卡记录还在，静默删除等于毁数据
    · 不覆盖 face_status —— 本地「录没录脸」是当场采出来的事实，Web 端那个 0/1 是它自己的冗余标记
    · 不覆盖 dept（院系）—— Web 端没有院系字段，拿专业去填是错的
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from repository import db as rdb  # noqa: E402
from service import bridge_service as B  # noqa: E402


def print_report(rep: B.SyncReport, students_total: int) -> None:
    tag = "预览" if rep.dry_run else "结果"
    print(f"\n[{tag}] 来源：{rep.web_db}")
    print(f"  读到 {students_total} 人 · {rep.summary()}")

    errs = rep.error_rows()
    if errs:
        print(f"  有问题的行（最多显示 5 条，共 {len(errs)}）：")
        for e in errs[:5]:
            print(f"    {e.student_no or '?'} / {e.name or '?'}  → {e.message}")

    preview = [r for r in rep.rows if r.action in ("add", "update")][:5]
    if preview:
        print("  示例：")
        for r in preview:
            print(f"    {r.action:6s} {r.student_no}  {r.name}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="从 Web 管理端（students 表）同步学生名单到桌面端（person 表）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("重复学号策略默认 skip（跳过已存在）；加 --update 可刷新姓名/班级/专业/电话。\n"
                "无论哪种模式都不会改动 face_status 与院系 dept。"),
    )
    ap.add_argument("--web-db", default="",
                    help=f"Web 端库路径（默认 {B.WEB_DB_DEFAULT}）")
    ap.add_argument("--db", default="", help="本地库路径（默认 C.DB_PATH）")
    ap.add_argument("--yes", action="store_true", help="真的写入（默认只预览）")
    ap.add_argument("--update", action="store_true",
                    help="学号已存在时刷新资料（默认跳过）")
    args = ap.parse_args()

    web_db = args.web_db or str(B.WEB_DB_DEFAULT)
    mode = B.MODE_UPDATE if args.update else B.MODE_SKIP
    dry_run = not args.yes

    print("=" * 66)
    print("从 Web 管理端同步名单" + ("（预览模式，不会写库）" if dry_run else "（**将写入数据库**）"))
    print("=" * 66)
    print(f"来源库：{web_db}")
    print(f"目标库：{args.db or C.DB_PATH}")
    print(f"重复学号策略：{'刷新资料' if mode == B.MODE_UPDATE else '跳过'}")

    try:
        students = B.read_web_students(web_db)
    except B.BridgeError as exc:
        print(f"\n❌ {exc}")
        return 2

    if not students:
        print("\n⚠️ Web 端 students 表是空的，没什么可同步。")
        return 0

    conn = rdb.connect(args.db or None)
    try:
        rep = B.sync_roster(conn, students, mode=mode, dry_run=dry_run, web_db=web_db)
        print_report(rep, len(students))

        if not dry_run and rep.changed:
            # 同步完立刻给个「现在本地是什么样」，避免"以为同步成了"
            total = int(conn.execute("SELECT COUNT(*) AS n FROM person").fetchone()["n"])
            with_face = int(conn.execute(
                "SELECT COUNT(DISTINCT person_id) AS n FROM face_feature").fetchone()["n"])
            print(f"\n本地现状：名单 {total} 人 · 已录脸 {with_face} 人")
    finally:
        rdb.close(conn)

    print("\n" + "=" * 66)
    print(f"汇总：{rep.summary()}")
    if dry_run:
        print("\n以上只是预览。确认无误后加 --yes 真正写入：")
        print(f"  python tools/sync_from_web.py --yes"
              + (" --update" if args.update else ""))
    else:
        print("提示：本次不会删除本地任何学生（Web 端删除不会同步过来）。")
    return 1 if (rep.errors and not rep.changed) else 0


if __name__ == "__main__":
    sys.exit(main())
