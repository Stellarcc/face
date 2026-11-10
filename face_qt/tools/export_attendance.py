"""把桌面端打卡记录导出成标准 JSON / CSV，交给 Web 管理端。

为什么需要：桌面端打的卡，教务在 Web 后台里看不见 —— 他只能来问「今天谁没来」，
而这个答案本该由系统给出。本脚本把 attendance 连上 person 导出，字段带上
相似度与门控诊断，让 Web 端不只知道「谁打了卡」，还能回答「某人为什么没打上」。

用法：
    python tools/export_attendance.py                    # 导全部到 face_data/exports/
    python tools/export_attendance.py --out D:\\att.json  # 指定文件
    python tools/export_attendance.py --session 2026-11-10-AM
    python tools/export_attendance.py --since 2026-11-01 --until 2026-11-10
    python tools/export_attendance.py --format csv --out att.csv

输出结构（JSON）：
    {
      "schema": "attendance.v1",
      "exported_at": "2026-11-10 09:30:00",
      "source": "desktop-face-engine",
      "count": 8,
      "records": [
        {"student_no": "...", "name": "...", "class_name": "...", "major": "...",
         "ts": "...", "session_key": "2026-11-10-AM", "method": "face",
         "similarity": 0.62, "runner_up_sim": 0.31, "gap": 0.31,
         "sharpness": 41.2, "brightness": 120.5}
      ]
    }

★ `gap` = similarity − runner_up_sim。它是「这个人到底有多确定」的度量：
  gap 接近 0 说明库里有两个长得很像的人，打卡结果值得人工复核。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from repository import db as rdb  # noqa: E402
from service import bridge_service as B  # noqa: E402

CSV_FIELDS = ["student_no", "name", "class_name", "major", "ts", "session_key",
              "method", "similarity", "runner_up_sim", "gap", "sharpness", "brightness"]


def default_out(ext: str) -> Path:
    from datetime import datetime
    out_dir = Path(C.DATA_DIR) / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out_dir / f"attendance_{stamp}.{ext}"


def print_preview(records: list[dict], n: int = 5) -> None:
    if not records:
        return
    print(f"\n前 {min(n, len(records))} 条：")
    for r in records[:n]:
        sim = r["similarity"]
        gap = r["gap"]
        sim_s = f"{sim:.3f}" if isinstance(sim, (int, float)) else "-"
        gap_s = f"{gap:.3f}" if isinstance(gap, (int, float)) else "-"
        print(f"  {r['ts']}  {r['session_key']:16s}  {r['student_no']}  {r['name']}"
              f"  sim={sim_s} gap={gap_s}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="导出桌面端打卡记录（JSON / CSV），供 Web 管理端导入",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="不带任何筛选参数时导出全部记录。",
    )
    ap.add_argument("--db", default="", help="本地库路径（默认 C.DB_PATH）")
    ap.add_argument("--out", default="", help="输出文件（默认 face_data/exports/attendance_<时间>.json）")
    ap.add_argument("--format", choices=("json", "csv"), default="json", help="导出格式")
    ap.add_argument("--session", default="", help="只导某个时段，如 2026-11-10-AM")
    ap.add_argument("--since", default="", help="起始时间（ISO8601 前缀，如 2026-11-01）")
    ap.add_argument("--until", default="", help="结束时间")
    ap.add_argument("--limit", type=int, default=0, help="最多导出多少条（默认全部）")
    args = ap.parse_args()

    print("=" * 66)
    print("导出打卡记录")
    print("=" * 66)
    print(f"库：{args.db or C.DB_PATH}")

    conn = rdb.connect(args.db or None)
    try:
        stats = B.attendance_stats(conn)
        print(f"本地共 {stats['records']} 条记录 · {stats['people']} 人 · "
              f"{stats['sessions']} 个时段"
              + (f" · {stats['first_ts']} ~ {stats['last_ts']}" if stats["records"] else ""))

        records = B.export_attendance(
            conn,
            session_key=args.session or None,
            since=args.since or None,
            until=args.until or None,
            limit=args.limit or None,
        )
    finally:
        rdb.close(conn)

    if not records:
        print("\n⚠️ 没有符合条件的记录，未生成文件。")
        return 0

    out = Path(args.out) if args.out else default_out(args.format)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "csv":
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(records)
    else:
        payload = B.build_export_payload(
            records,
            note="由桌面识别引擎导出；如需重新导入 Web 端，请按 student_no 对齐",
        )
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    print_preview(records)
    size_kb = out.stat().st_size / 1024
    print(f"\n✅ 已导出 {len(records)} 条 → {out}（{size_kb:.1f} KB，{args.format.upper()}）")
    print(f"   schema={B.EXPORT_SCHEMA} · 字段：{', '.join(CSV_FIELDS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
