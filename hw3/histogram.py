#histogram

import os
import numpy as np
import matplotlib.pyplot as plt

from sobel import load_image


def calculate_histogram(image):
    #把图像展开为一维数组，统计各灰度值出现的次数
    hist = np.bincount(image.ravel(), minlength=256)

    return hist


def histogram_equalization(image):
    
    #计算灰度直方图
    hist = calculate_histogram(image)

    #计算各灰度值出现的概率
    probability = hist / image.size

    #计算累积分布函数 CDF
    cdf = np.cumsum(probability)

    #建立灰度映射表
    lut = np.round(255 * cdf).astype(np.uint8)

    #根据映射表替换原图中的灰度值
    result = lut[image]

    return result


def main():
    
    #读取原始灰度图像
    image = load_image()

    #进行直方图均衡化
    result = histogram_equalization(image)

    #统计均衡化前后的直方图
    hist_before = calculate_histogram(image)
    hist_after = calculate_histogram(result)

    #可视化
    plt.figure(figsize=(12, 8))

    #原始图像
    plt.subplot(2, 2, 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("Original Image")
    plt.axis("off")

    #均衡化后的图像
    plt.subplot(2, 2, 2)
    plt.imshow(result, cmap="gray", vmin=0, vmax=255)
    plt.title("Equalized Image")
    plt.axis("off")

    #原始直方图
    plt.subplot(2, 2, 3)
    plt.bar(np.arange(256), hist_before, width=1)
    plt.title("Original Histogram")
    plt.xlabel("Gray Level")
    plt.ylabel("Pixel Count")
    plt.xlim(0, 255)

    #均衡化直方图
    plt.subplot(2, 2, 4)
    plt.bar(np.arange(256), hist_after, width=1)
    plt.title("Equalized Histogram")
    plt.xlabel("Gray Level")
    plt.ylabel("Pixel Count")
    plt.xlim(0, 255)

    #保存结果
    save_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(save_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "histogram.png"), dpi=150)


if __name__ == "__main__":
    main()