"""四道题共用的基础函数。

本文件只依赖 NumPy 和 Matplotlib，提供的都是手工实现：
  * 二维卷积 convolve2d
  * 高斯核 gaussian_kernel
  * Sobel 梯度 sobel_gradient
  * 显示用归一化 to_uint8 / signed_to_uint8
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def setup_plot() -> None:
    """设置中文字体、负号和统一分辨率，避免标题出现方块或乱码。"""
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.titlesize": 11,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _as_2d_float(image: np.ndarray, name: str = "image") -> np.ndarray:
    """把输入转成 float64 二维数组；uint8 直接参与乘加会溢出。"""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是二维灰度图，当前 shape={arr.shape}")
    return arr


def convolve2d(image: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """手写二维卷积（不调用 cv2.filter2D）。

    先按 ``border`` 方式补边，再让卷积核逐像素滑动并做对应元素乘积求和。
    默认使用 ``reflect``，它与 OpenCV 的 ``BORDER_REFLECT_101`` 一致，
    因此 Sobel 结果可以和 ``cv2.Sobel`` 做逐像素核对。
    """
    image = _as_2d_float(image, "image")
    kernel = _as_2d_float(kernel, "kernel")
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("卷积核的高和宽都必须是奇数")
    if kh == 0 or kw == 0:
        raise ValueError("卷积核不能为空")

    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=border)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            window = padded[i:i + kh, j:j + kw]
            out[i, j] = np.sum(window * kernel)
    return out


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """生成归一化的二维高斯卷积核。"""
    if size <= 0 or size % 2 == 0:
        raise ValueError("size 必须是正奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")

    axis = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def sobel_gradient(
    gray: np.ndarray, border: str = "reflect"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """手写 Sobel 算子。

    返回 ``(Gx, Gy, magnitude, angle)``：
      * Gx = 水平方向（x 方向）的一阶导数，突出竖直边缘；
      * Gy = 竖直方向（y 方向）的一阶导数，突出水平边缘；
      * magnitude = sqrt(Gx^2 + Gy^2)；
      * angle = atan2(Gy, Gx)，范围 [0, 180)（无向梯度方向）。
    """
    gray = _as_2d_float(gray, "gray")
    kernel_x = np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    kernel_y = np.array(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        dtype=np.float64,
    )

    gx = convolve2d(gray, kernel_x, border=border)
    gy = convolve2d(gray, kernel_y, border=border)
    magnitude = np.hypot(gx, gy)
    # 取模 180：梯度反向（相差 180°）对应同一条无向边缘。
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    return gx, gy, magnitude, angle


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """把浮点结果线性拉伸到 0~255，便于用灰度图显示。"""
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - lo) / (hi - lo) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def signed_to_uint8(arr: np.ndarray, limit: float | None = None) -> np.ndarray:
    """以 0 为中心显示有正负号的梯度图。

    默认把 ``[-max|arr|, +max|arr|]`` 线性映射到 ``[0, 255]``，
    0 对应中灰 128，便于同时观察梯度方向与强度。
    """
    arr = np.asarray(arr, dtype=np.float64)
    if limit is None:
        limit = float(np.max(np.abs(arr))) if arr.size else 0.0
    if limit < 1e-12:
        return np.full(arr.shape, 128, dtype=np.uint8)
    scaled = (arr / limit + 1.0) * 127.5
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
