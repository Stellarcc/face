"""service.photo_backup —— 把某人的照片**移动**到 `face_data/_deleted/` 备份。

为什么单独一个模块（2026-10-20）：
    `roster_service`（清空样本）和 `person_admin_service`（彻底删除）都需要
    「删 DB 行之前先把照片挪走」。放在任一 service 里都会让另一个反向依赖它，
    所以抽成最小的共享单元。

为什么用 move 而不是删除：
    DB 行删掉不可撤销，但照片还在 —— 万一删错了，还能凭照片重建样本。
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from core import config as C
from repository import photo_repo


def backup_person_photos(conn, person_id: int, student_no: str,
                         tag: str) -> Path | None:
    """把该生全部照片移到 `face_data/_deleted/<时间戳>_<tag>/<学号>/`。

    Args:
        tag: 用途标记，进目录名，便于事后辨认是谁删的、为什么删
             （`ui_clear` 重新采集 / `ui_delete` 彻底删除 / `admin_import` …）。

    Returns:
        备份目录；没有照片可移时返回 None。
    """
    rows = photo_repo.list_photos(conn, person_id)
    moves: list[Path] = []
    for r in rows:
        for key in ("raw_path", "aligned_path"):
            p = photo_repo.abs_path(r[key] if key in r.keys() else None)
            if p is not None and Path(p).exists():
                moves.append(Path(p))
    if not moves:
        return None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(C.PHOTOS_DIR).parent / "_deleted" / f"{stamp}_{tag}" / (
        student_no or "unknown")
    moved = 0
    for src in moves:
        dst = root / src.name
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            # 同名冲突（同一张图既是 raw 又是 aligned 的极端情况）→ 加序号
            if dst.exists():
                dst = root / f"{src.stem}_{moved}{src.suffix}"
            # 用 shutil.move 而不是 os.replace：万一日后照片目录被指到别的盘，
            # replace 会抛 EXDEV（跨设备），move 会自动退化成复制+删除。
            shutil.move(str(src), str(dst))
            moved += 1
        except OSError:
            # ★ 只吞「文件系统层面的失败」（被占用 / 权限 / 跨盘复制中断）。
            #   绝不要写成 `except Exception: pass` —— 那样连 NameError、
            #   AttributeError 这类**代码写错**也会被吞掉，表现为
            #   "返回 None（没有照片可移）"，排查时完全看不出真因。
            #   这一条是 2026-10-20 真踩过的：漏了 `import shutil`，
            #   被宽捕获伪装成"没有照片"，3 条断言全挂却没有任何报错。
            pass
    return root if moved else None
