"""core.recognizer —— 人脸特征提取（SFace）。

链路（设计方案 5.1）：
    5 关键点 ──对齐（相似变换）──▶ 112×112 对齐脸 ──SFace──▶ 128 维原始向量 ──L2──▶ 单位向量

四个必须记住的点：

1. **对齐不是神经网络，是相似变换**（旋转+缩放+平移）。
   它由 5 个关键点唯一确定，所以同一个人的不同姿态会被"摆正"到同一姿势，
   这也是 SFace 能对姿态鲁棒的根源。

2. **★ 绝对不能用 `cv2.FaceRecognizerSF.alignCrop()`（2026-10-14 实测的重大坑）**。
   本机 OpenCV 4.11.0.86 上，`alignCrop` 输出的 112×112 图**约 40% 概率是错的**
   —— 实测抓到过「纯背景灰」、「整体暗 7 倍」、「全黑(sum=0)」三类错误输出，
   且错误输出在整个进程生命周期内**在若干个离散值之间跳变**。
   下游 SFace 对输入极敏感，一张暗 7 倍的图会得到余弦相似度低至 0.11 的垃圾特征，
   **不报错、不崩，但识别率直接崩盘**。

   我们从 OpenCV 源码（modules/objdetect/src/face_recognize.cpp）逐行复刻了
   它内部的 Umeyama 相似变换，改用 `cv2.warpAffine` 自己做对齐，
   实测输出**完全确定（20 次 hash 全同）**，且与数学正确解一致。

   所以本模块的 `align()` **不再调用 `impl.alignCrop`**。
   `getSimilarityTransformMatrix()` 是那个算法的 Python 复刻。

3. **L2 归一化必须在出口统一做**（A3-2 硬门槛）。
   不做归一化时 `a·b = |a||b|cosθ`，余弦相似度退化成"带长度的点积"：
   向量模长一大，相似度就虚高，**不报错、不崩，但数值全错**。
   所以在 `feature()` 出口把长度锁死为 1，之后一切点积就是纯余弦。

4. **模型路径必须过 `ascii_mirror`**。
   OpenCV 的 ONNX 加载器读不了中文路径，报 `Can't read ONNX file`，
   而文件本身完全没问题 —— 本项目路径含中文，这是头号坑。

本类**不做**：门控、去重、入库、存图。那些是 service 的事。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config as C  # noqa: E402
from model_path import ascii_mirror  # noqa: E402

# SFace 的对齐输出尺寸，OpenCV 内部固定 112×112，这里显式写出便于测试断言
ALIGN_SIZE = (112, 112)

# SFace 的 5 点标准模板（眼/眼/鼻/嘴角/嘴角），坐标定义在 112×112 画布上。
# 数值来自 OpenCV 源码 modules/objdetect/src/face_recognize.cpp
# 里 getSimilarityTransformMatrix() 的 dst。
SFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)

# 模板点的质心（OpenCV 源码里硬编码的 dst_mean，注意它和模板点均值的数值一致性）
_TEMPLATE_MEAN = np.array([56.0262, 71.9008], dtype=np.float64)


def get_similarity_transform_matrix(src: np.ndarray) -> np.ndarray:
    """由 5 个关键点求「图 → 112×112 模板」的相似变换矩阵（2×3）。

    这是 OpenCV `FaceRecognizerSF::alignCrop` 内部 Umeyama 算法的**逐行 Python 复刻**
    （见 modules/objdetect/src/face_recognize.cpp 的 getSimilarityTransformMatrix）。

    之所以要复刻而不是直接用 `impl.alignCrop()`：本机 OpenCV 4.11.0.86 的
    `alignCrop` 有约 40% 概率输出错误图（纯背景/暗图/全黑），详见模块 docstring 第 2 条。

    Args:
        src: (5,2) float，顺序为 左眼、右眼、鼻尖、左嘴角、右嘴角（原图坐标）。

    Returns:
        (2,3) float64 仿射矩阵，可直接喂 `cv2.warpAffine`。
    """
    src = np.asarray(src, dtype=np.float64).reshape(5, 2)
    dst = SFACE_TEMPLATE

    src_mean = src.mean(axis=0)
    dst_mean = _TEMPLATE_MEAN

    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    # A = (1/5) * dst_demean^T @ src_demean
    A = np.zeros((2, 2), dtype=np.float64)
    A[0, 0] = float((dst_demean[:, 0] * src_demean[:, 0]).sum()) / 5.0
    A[0, 1] = float((dst_demean[:, 0] * src_demean[:, 1]).sum()) / 5.0
    A[1, 0] = float((dst_demean[:, 1] * src_demean[:, 0]).sum()) / 5.0
    A[1, 1] = float((dst_demean[:, 1] * src_demean[:, 1]).sum()) / 5.0

    # d 决定是否要翻转（防止镜像）
    d = np.array([1.0, 1.0], dtype=np.float64)
    det_a = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if det_a < 0:
        d[1] = -1.0

    u, s, vt = np.linalg.svd(A)

    smax = max(float(s[0]), float(s[1]))
    tol = smax * 2.0 * float(np.finfo(np.float32).tiny)
    rank = int(float(s[0]) > tol) + int(float(s[1]) > tol)

    det_u = u[0, 0] * u[1, 1] - u[0, 1] * u[1, 0]
    det_vt = vt[0, 0] * vt[1, 1] - vt[0, 1] * vt[1, 0]

    T = np.eye(3, dtype=np.float64)
    if rank == 1:
        if det_u * det_vt > 0:
            T[:2, :2] = u @ vt
        else:
            d_save = d[1]
            d[1] = -1.0
            T[:2, :2] = u @ np.diag(d) @ vt
            d[1] = d_save
    else:
        T[:2, :2] = u @ np.diag(d) @ vt

    var1 = float((src_demean[:, 0] ** 2).sum()) / 5.0
    var2 = float((src_demean[:, 1] ** 2).sum()) / 5.0
    denom = var1 + var2
    if denom < 1e-12:
        raise ValueError("关键点退化（方差≈0），无法求相似变换")
    scale = (1.0 / denom) * (float(s[0]) * d[0] + float(s[1]) * d[1])

    ts = T[:2, :2] @ src_mean
    T[0, 2] = dst_mean[0] - scale * ts[0]
    T[1, 2] = dst_mean[1] - scale * ts[1]
    T[:2, :2] *= scale

    return np.ascontiguousarray(T[:2, :])


class RecognizerError(RuntimeError):
    """识别器初始化/调用失败。"""


class FaceRecognizer:
    """SFace 封装。5 关键点 → 112×112 对齐脸 → 128 维 L2 单位向量。

    用法：
        rec = FaceRecognizer()
        feat = rec.feature(image_bgr, landmarks)      # (128,) float32，范数≈1
        aligned = rec.align(image_bgr, landmarks)     # (112,112,3) uint8
    """

    def __init__(self, model_path=None, *, lazy: bool = False):
        self.model_path = Path(model_path or C.SFACE_MODEL)
        self._impl = None
        self._load_error: str | None = None
        if not lazy:
            self._ensure()

    # ------------------------------------------------------------ 加载

    def _ensure(self):
        if self._impl is not None:
            return self._impl
        if not self.model_path.exists():
            raise RecognizerError(f"SFace 模型不存在: {self.model_path}")
        try:
            # ★ 中文路径必须镜像
            ascii_path = ascii_mirror(self.model_path)
        except Exception as exc:  # pragma: no cover - 镜像失败极少见
            raise RecognizerError(f"路径转换失败: {exc}") from exc
        try:
            self._impl = cv2.FaceRecognizerSF.create(ascii_path, "")
        except cv2.error as exc:
            raise RecognizerError(
                f"SFace 加载失败（{self.model_path.name}）: {exc}"
            ) from exc
        if self._impl is None:
            raise RecognizerError("FaceRecognizerSF.create 返回 None")
        return self._impl

    @property
    def ok(self) -> bool:
        """是否已成功加载。"""
        try:
            self._ensure()
            return True
        except RecognizerError as exc:
            self._load_error = str(exc)
            return False

    # ------------------------------------------------------------ 对齐

    def align(self, image_bgr: np.ndarray, landmarks) -> np.ndarray:
        """用 5 个关键点做相似变换，输出 (112,112,3) uint8 对齐脸。

        ★ 本方法**不使用** `cv2.FaceRecognizerSF.alignCrop()` ——
          本机 OpenCV 4.11.0.86 的 alignCrop 有约 40% 概率输出错误图
          （纯背景 / 暗 7 倍 / 全黑，见模块 docstring 第 2 条）。
          这里改用自实现的 Umeyama 相似变换 + `cv2.warpAffine`，
          输出完全确定，且与数学正确解一致。

        参数与 OpenCV 原实现保持一致：INTER_LINEAR、BORDER_CONSTANT、borderValue=0。

        Args:
            image_bgr: 原图（BGR，uint8）。
            landmarks: (5,2) 或 (10,) 的 float 数组，顺序为
                       左眼、右眼、鼻尖、左嘴角、右嘴角。

        Raises:
            ValueError: 图像为空或关键点形状不对。
            RecognizerError: OpenCV 调用失败。
        """
        # 确保模型已加载（保持与旧实现一致的「构造即校验」语义）
        self._ensure()

        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("图像为空")

        pts = self._norm_landmarks(landmarks)
        try:
            warp_mat = get_similarity_transform_matrix(pts)
        except ValueError:
            raise
        try:
            aligned = cv2.warpAffine(
                image_bgr, warp_mat, ALIGN_SIZE,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        except cv2.error as exc:
            raise RecognizerError(f"warpAffine 失败: {exc}") from exc
        if aligned is None:
            raise RecognizerError("warpAffine 返回 None（检查关键点是否合理）")

        return np.ascontiguousarray(aligned)

    # ------------------------------------------------------------ 特征

    def feature_raw(self, image_bgr: np.ndarray, landmarks) -> np.ndarray:
        """取 128 维**原始**特征（未归一化，float32）。调试/matcher 用。

        返回的是**独立可写数组**（显式 copy），不是 OpenCV 的缓冲视图 ——
        避免调用方在后续调用中拿到被覆写的旧数据。
        """
        impl = self._ensure()
        aligned = self.align(image_bgr, landmarks)
        try:
            feat = impl.feature(aligned)
        except cv2.error as exc:
            raise RecognizerError(f"feature 失败: {exc}") from exc
        if feat is None:
            raise RecognizerError("feature 返回 None")
        return np.asarray(feat, dtype=np.float32).reshape(-1).copy()

    def feature(self, image_bgr: np.ndarray, landmarks) -> np.ndarray:
        """取 128 维 **L2 归一化**特征（A3-2：范数必须 ≈ 1）。

        这是对外唯一该用的特征出口。不要绕过它直接用 feature_raw。
        """
        raw = self.feature_raw(image_bgr, landmarks)
        return l2_normalize(raw)

    def feature_from_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """已有对齐脸时直接提特征（省一次 alignCrop）。同样做 L2。"""
        impl = self._ensure()
        if aligned_bgr is None or aligned_bgr.size == 0:
            raise ValueError("对齐图为空")
        if aligned_bgr.shape[:2] != (112, 112):
            aligned_bgr = cv2.resize(aligned_bgr, ALIGN_SIZE, interpolation=cv2.INTER_LINEAR)
        feat = impl.feature(aligned_bgr)
        if feat is None:
            raise RecognizerError("feature 返回 None")
        return l2_normalize(np.asarray(feat, dtype=np.float32).reshape(-1))

    # ------------------------------------------------------------ 工具

    @staticmethod
    def _norm_landmarks(landmarks) -> np.ndarray:
        """统一关键点形状到 (5,2) float32。"""
        if landmarks is None:
            raise ValueError("关键点为空")
        arr = np.asarray(landmarks, dtype=np.float32).reshape(-1)
        if arr.size == 10:
            return arr.reshape(5, 2)
        if arr.size == 15:
            # 兼容传进来的整行 YuNet 输出：后 10 位是 5 点
            return arr[4:14].reshape(5, 2)
        raise ValueError(f"关键点应为 5×2 或 10 个数，实际 {arr.size}")

    @staticmethod
    def similarity(feat_a, feat_b) -> float:
        """两个**已归一化**特征的点积 = 余弦相似度。"""
        a = np.asarray(feat_a, dtype=np.float32).reshape(-1)
        b = np.asarray(feat_b, dtype=np.float32).reshape(-1)
        return float(np.dot(a, b))


# ---------------------------------------------------------------- 模块函数

def l2_normalize(vec) -> np.ndarray:
    """L2 归一化到单位长度。零向量原样返回（防除零）。"""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1).copy()
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return arr
    return (arr / n).astype(np.float32)


def cosine(a, b) -> float:
    """余弦相似度（内部先归一化，容许输入非单位向量）。"""
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def cosine_matrix(gallery: np.ndarray, query: np.ndarray) -> np.ndarray:
    """批量余弦：gallery (M,128) × query (128,) → (M,) 相似度数组。

    两端都假定已归一化；这里不重复归一化以省时间（M4 每帧都调）。
    """
    g = np.asarray(gallery, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    if g.size == 0:
        return np.zeros((0,), dtype=np.float32)
    return g @ q
