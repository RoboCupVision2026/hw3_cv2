from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def histogram(img):
    hist = np.zeros(256, dtype = np.int64)
    h, w = img.shape

    for i in range(h):
        for j in range(w):
            hist[img[i, j]] += 1

    return hist

def equalize_histogram(img):
    h, w = img.shape

    # 1. 统计灰度直方图
    hist = histogram(img)

    # 2. 计算各灰度值的概率
    pdf = hist / (h * w)

    # 3. 计算累计分布函数
    cdf = np.zeros(256, dtype = np.float64)
    cdf[0] = pdf[0]

    for i in range(1, 256):
        cdf[i] = cdf[i - 1] + pdf[i]

    # 4. 构造灰度映射表（四舍五入）
    mapping = np.floor(
        255 * cdf + 0.5
    ).clip(0, 255).astype(np.uint8)

    # 5. 对原始像素进行映射
    result = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            result[i, j] = mapping[img[i, j]]
    
    return result

img = data.camera()

img = (
    img.astype(np.float64) * 0.4 + 60
).astype(np.uint8)

result = equalize_histogram(img)

plt.figure(figsize = (12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap = "gray", vmin = 0, vmax = 255)
plt.title("Original Image")

plt.subplot(2, 2, 2)
plt.imshow(result, cmap = "gray", vmin = 0, vmax = 255)
plt.title("Equalized Image")

plt.subplot(2, 2, 3)
plt.bar(np.arange(256), histogram(img), width = 1)
plt.xlim(0, 255)
plt.title("Original Histogram")

plt.subplot(2, 2, 4)
plt.bar(np.arange(256), histogram(result), width = 1)
plt.xlim(0, 255)
plt.title("Equalized Histogram")

plt.tight_layout()
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok = True)
plt.savefig(output_dir / "histogram.png")
plt.show()
