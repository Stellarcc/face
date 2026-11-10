"""模型加载路径适配 —— 解决 OpenCV 不支持中文路径的问题。

★ 本机实测（2026-10-14）：
    cv2.FaceDetectorYN.create(r"<含中文的路径>\\yunet.onnx", ...)
    → cv2.error: Can't read ONNX file ... in function 'ONNXImporter::ONNXImporter'

    同一文件复制到 C:\\...\\Temp\\yunet.onnx 后立刻成功。

    根因：OpenCV 的 DNN / ONNX 解析器在 Windows 上按 ANSI 处理文件路径，
          非 ASCII（中文）路径会被破坏，表现为「文件读不了」，
          而文件本身完全合法（可用 protobuf 正常解析）。

    注意：cv2.imread 有「中文路径」的经典解法（np.fromfile + imdecode），
          但 cv2.FaceDetectorYN / FaceRecognizerSF 是构造函数直接吃路径字符串，
          没有 bytes 入口 —— 所以只能在「喂给它之前」把路径变成 ASCII。

解法：不复制整个大文件，而是做 hardlink / symlink；
      失败则退回 shutil.copy。镜像放在 %TEMP%\\face_models_ascii\\ 下，
      按「原路径哈希 + 文件名」命名，保证不同模型不互相覆盖。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def is_ascii_path(path: Path | str) -> bool:
    """路径是否全 ASCII（含盘符）。"""
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def ascii_mirror(path: Path | str) -> str:
    """确保返回一个「指向同一文件、且全 ASCII」的路径。

    · 已经是 ASCII → 原样返回
    · 含非 ASCII → 在 %TEMP% 下建镜像（优先 hardlink，退回 copy）

    Returns:
        可直接喂给 cv2.FaceDetectorYN.create / FaceRecognizerSF.create 的路径
    """
    path = Path(path)
    if not path.exists():
        return str(path)
    if is_ascii_path(path):
        return str(path)

    cache_dir = Path(tempfile.gettempdir()) / "face_models_ascii"
    cache_dir.mkdir(parents=True, exist_ok=True)

    key = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    target = cache_dir / f"{key}_{path.name}"

    # 已存在且大小一致 → 直接复用
    if target.exists() and target.stat().st_size == path.stat().st_size:
        return str(target)

    # 优先 hardlink（不占额外空间）
    try:
        if target.exists():
            target.unlink()
        os.link(path, target)
        return str(target)
    except (OSError, NotImplementedError):
        pass

    # 退回复制
    shutil.copy2(path, target)
    return str(target)


def probe_non_ascii(workspace: str) -> bool:
    """诊断：当前工作区路径是否含非 ASCII（决定是否需要镜像）。"""
    return not is_ascii_path(workspace)
