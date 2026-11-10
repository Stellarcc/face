"""命令行导入学生名单（Excel / CSV）。

为什么除了界面还给一个 CLI：
    1. 界面的文件对话框只能"选一个文件"，批量给好几个班的表时要一个个点；
    2. 出问题时能脱离 PyQt 单独验证"到底能不能读这个文件"；
    3. 教务工给文件后，一行命令导完，不用开程序。

用法：
    python tools/import_roster.py 名单.xlsx                # 只预览（不写库）
    python tools/import_roster.py 名单.xlsx --yes          # 真的写入
    python tools/import_roster.py 名单.xlsx --yes --update # 已存在的更新姓名/院系
    python tools/import_roster.py a.xlsx b.csv --yes       # 一次导多个文件

★ 默认是**只预览**。批量写库的操作不应该"回车就执行"。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from repository import db as rdb  # noqa: E402
from service import person_admin_service as PA  # noqa: E402


def print_report(rep: PA.ImportReport, *, files: str = "") -> None:
    tag = "预览" if rep.dry_run else "结果"
    print(f"\n[{tag}] {files or rep.path}")
    print(f"  {rep.summary()}")
    if rep.header_skipped:
        print("  （已自动跳过表头行）")

    errs = rep.error_rows()
    if errs:
        print(f"  有问题的行（最多显示 5 条，共 {len(errs)}）：")
        for e in errs[:5]:
            who = f"{e.student_no or '?'} / {e.name or '?'}"
            print(f"    第 {e.line} 行  {who}  → {e.message}")
        if len(errs) > 5:
            print(f"    … 还有 {len(errs) - 5} 条")

    # 展示前几条新增/更新的内容，让人能核对"没导错文件"
    preview = [r for r in rep.rows if r.action in ("add", "update")][:3]
    if preview:
        print("  示例：")
        for r in preview:
            print(f"    {r.action:6s} {r.student_no}  {r.name}  {r.dept}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="从 Excel(.xlsx) 或 CSV 导入学生名单",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="每行需要 3 列：学号, 姓名, 院系（院系可空；可以有表头）")
    ap.add_argument("files", nargs="+", help="名单文件（.xlsx / .csv / .txt）")
    ap.add_argument("--yes", action="store_true", help="真的写入（默认只预览）")
    ap.add_argument("--update", action="store_true",
                    help="学号已存在时更新姓名/院系（默认跳过）")
    ap.add_argument("--db", type=str, default="", help="库路径（默认 C.DB_PATH）")
    args = ap.parse_args()

    paths = [Path(p) for p in args.files]
    missing = [p for p in paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"❌ 文件不存在：{p}")
        return 2

    mode = PA.MODE_UPDATE if args.update else PA.MODE_SKIP
    dry_run = not args.yes

    print("=" * 62)
    print("导入学生名单" + ("（预览模式，不会写库）" if dry_run else "（**将写入数据库**）"))
    print("=" * 62)
    print(f"库：{args.db or C.DB_PATH}")
    print(f"重复学号策略：{'更新姓名/院系' if mode == PA.MODE_UPDATE else '跳过'}")

    conn = rdb.connect(args.db or None)
    total_added = total_updated = total_errors = 0
    try:
        for p in paths:
            try:
                rep = PA.import_roster(conn, p, mode=mode, dry_run=dry_run)
            except Exception as exc:
                print(f"\n❌ {p.name} 读取失败：{exc}")
                total_errors += 1
                continue
            print_report(rep, files=p.name)
            total_added += rep.added
            total_updated += rep.updated
            total_errors += rep.errors
    finally:
        rdb.close(conn)

    print("\n" + "=" * 62)
    verb = "将新增" if dry_run else "已新增"
    verb2 = "将更新" if dry_run else "已更新"
    print(f"汇总：{verb} {total_added} 人 · {verb2} {total_updated} 人"
          f" · 错误 {total_errors} 行")
    if dry_run:
        print("\n以上只是预览。确认无误后加 --yes 真正写入：")
        print(f"  python tools/import_roster.py {' '.join(args.files)} --yes"
              + (" --update" if args.update else ""))
    return 1 if total_errors and not (total_added or total_updated) else 0


if __name__ == "__main__":
    sys.exit(main())
