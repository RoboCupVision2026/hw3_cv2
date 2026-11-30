from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def convolution(img, kernel):
    h, w = img.shape
    k = kernel.shape[0]
    r = k // 2

    # 1. 复制边缘像素，使滤波窗口也能覆盖图像边界
    padded = np.pad(img, r, mode = "edge")
    result = np.zeros((h, w), dtype = np.float64)

    # 2. 窗口逐像素滑动，将邻域与核对应位置的乘积求和
    for i in range(h):
        for j in range(w):
            region = padded[i : i + k, j : j + k]
            result[i, j] = np.sum(region * kernel)
    return result

def sobel(img):
    # 1. 构造 x、y 方向的 Sobel 核，分别计算左右、上下的灰度变化
    kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])
    ky = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])
    # 2. 分别滤波，保留两个方向的有符号梯度
    Ix = convolution(img, kx)
    Iy = convolution(img, ky)

    # 3. 计算梯度幅值，合并两个方向的边缘响应
    M = np.sqrt(Ix ** 2 + Iy ** 2)
    return Ix, Iy, M

img = data.camera()
Ix, Iy, M = sobel(img)

plt.figure(figsize = (12, 8))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap = "gray")
plt.title("Original Image")

plt.subplot(2, 2, 2)
# 显示绝对值，使由暗到亮和由亮到暗的边缘都可见
plt.imshow(np.abs(Ix), cmap = "gray")
plt.title("X Gradient |Ix|")

plt.subplot(2, 2, 3)
plt.imshow(np.abs(Iy), cmap = "gray")
plt.title("Y Gradient |Iy|")

plt.subplot(2, 2, 4)
plt.imshow(M, cmap = "gray")
plt.title("Gradient Magnitude")

plt.tight_layout()
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok = True)
plt.savefig(output_dir / "sobel.png")
plt.show()
