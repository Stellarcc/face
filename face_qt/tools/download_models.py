"""下载 YuNet / SFace 模型（多源回退）。

用法：python tools/download_models.py

优先本地已有文件；其次国内镜像；最后官方源。
GitHub raw 在国内经常被墙，所以主用镜像。
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C

TARGETS = {
    C.YUNET_MODEL.name: {
        "size_hint": 232589,
        "urls": [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://hf-mirror.com/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        ],
    },
    C.SFACE_MODEL.name: {
        "size_hint": 38696353,
        "urls": [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://hf-mirror.com/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        ],
    },
}


def _ok(path: Path, hint: int) -> bool:
    """文件存在且大小接近期望（允许 5% 误差）。"""
    if not path.exists():
        return False
    return abs(path.stat().st_size - hint) <= max(hint * 0.05, 1024)


def download(name: str, info: dict) -> bool:
    dest = C.MODELS_DIR / name
    if _ok(dest, info["size_hint"]):
        print(f"  ✅ 已存在: {name} ({dest.stat().st_size:,} B)")
        return True

    for url in info["urls"]:
        print(f"  尝试: {url[:70]}...")
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1024:
                print(f"    ⚠️ 只拿到 {len(data)} B，跳过")
                continue
            dest.write_bytes(data)
            print(f"    ✅ 已下载 {len(data):,} B")
            return True
        except Exception as exc:
            print(f"    ❌ {type(exc).__name__}: {exc}")
    return False


def main() -> int:
    print("=" * 60)
    print("模型落地")
    print("=" * 60)
    print(f"目录: {C.MODELS_DIR}")
    all_ok = True
    for name, info in TARGETS.items():
        if not download(name, info):
            all_ok = False
            print(f"  ❌ {name} 下载失败，请手动放到 {C.MODELS_DIR}")
    print("=" * 60)
    print("✅ 全部就绪" if all_ok else "❌ 有文件缺失")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
