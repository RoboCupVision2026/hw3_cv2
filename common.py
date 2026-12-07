# 四道题共用的函数：卷积、高斯核、Sobel

import numpy as np
import matplotlib.pyplot as plt


def setup_plot():
    # 中文标题和负号，不加这两行图里会显示成方块
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def convolve2d(image, kernel, border="edge"):
    # 自己写的卷积：先补边，再拿核在图上滑，每个位置对应元素相乘求和
    # 转成 float 是必须的，uint8 相乘会溢出
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=border)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(padded[i:i + kh, j:j + kw] * kernel)
    return out


def gaussian_kernel(size=5, sigma=1.0):
    # 按高斯公式生成卷积核，最后除以总和归一化
    if size % 2 == 0:
        raise ValueError("size 必须是奇数")
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def sobel_gradient(gray):
    # Sobel 两个方向的核，然后调用上面的卷积
    # 方向取模 180，因为边缘方向转 180 度还是同一条边
    gray = np.asarray(gray, dtype=np.float64)
    kernel_x = np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=np.float64)
    kernel_y = np.array([[-1, -2, -1],
                         [0, 0, 0],
                         [1, 2, 1]], dtype=np.float64)
    gx = convolve2d(gray, kernel_x)
    gy = convolve2d(gray, kernel_y)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    return gx, gy, magnitude, angle


def to_uint8(arr):
    # 卷积结果是浮点数，imshow 显示前拉到 0~255
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
