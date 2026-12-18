# -*- coding: utf-8 -*-
# homework3 第 4 题：手动实现直方图均衡化并可视化结果
# 原理：s = T(r) = (L-1) * CDF(r)，让输出直方图尽量均匀分布，拉伸对比度

import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 让 matplotlib 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图像路径（绝对路径，避免工作目录问题）
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lena.jpg')


def histogram_equalization(image):
    # 手动实现直方图均衡化：输入灰度图 (uint8)，返回均衡化后的灰度图 (uint8)
    # 1. 统计灰度直方图（256 个 bin）
    hist = np.histogram(image, bins=256, range=(0, 256))[0]

    # 2. 累计分布函数 CDF
    cdf = hist.cumsum()

    # 3. 归一化映射表（LUT）
    # 注意减去 cdf_min：跳过直方图前端为 0 的灰度级，否则最暗像素
    # 映射不到 0，图像整体偏亮
    cdf_min = cdf[cdf > 0].min()
    total_pixels = image.size
    lut = np.round((cdf - cdf_min) / (total_pixels - cdf_min) * 255).astype(np.uint8)

    # 4. 查表映射
    return lut[image]


def main():
    # 读图并转灰度
    img = cv2.imread(IMAGE_PATH)
    assert img is not None, f"无法读取图像 '{IMAGE_PATH}'，请检查文件是否存在"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 手动实现直方图均衡化
    equalized = histogram_equalization(gray)

    # 与 OpenCV 对比验证
    cv_equalized = cv2.equalizeHist(gray)
    diff_pixels = np.sum(equalized != cv_equalized)
    print(f"手动实现与 cv2.equalizeHist 不同像素数: {diff_pixels} / {gray.size} "
          f"({diff_pixels / gray.size * 100:.2f}%)")

    # 均衡化前后统计信息
    print(f"原图:      min={gray.min():3d}  max={gray.max():3d}  "
          f"mean={gray.mean():.1f}  std={gray.std():.1f}")
    print(f"均衡化后:  min={equalized.min():3d}  max={equalized.max():3d}  "
          f"mean={equalized.mean():.1f}  std={equalized.std():.1f}")

    # 可视化：图像与直方图对比
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title('原图（灰度）')
    axes[0, 0].axis('off')

    axes[0, 1].hist(gray.ravel(), bins=256, range=(0, 256), color='gray')
    axes[0, 1].set_title('原图直方图')
    axes[0, 1].set_xlabel('灰度值')
    axes[0, 1].set_ylabel('像素数')

    axes[1, 0].imshow(equalized, cmap='gray')
    axes[1, 0].set_title('直方图均衡化后')
    axes[1, 0].axis('off')

    axes[1, 1].hist(equalized.ravel(), bins=256, range=(0, 256), color='gray')
    axes[1, 1].set_title('均衡化后直方图（分布被拉平）')
    axes[1, 1].set_xlabel('灰度值')
    axes[1, 1].set_ylabel('像素数')

    plt.tight_layout()
    plt.savefig('equalize_result.png', dpi=150, bbox_inches='tight')  # 保存结果图
    plt.show()


if __name__ == '__main__':
    main()
