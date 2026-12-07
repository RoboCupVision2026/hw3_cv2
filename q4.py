# 作业3 第4题：手动实现直方图均衡化
# 思路：统计直方图 -> 求累积分布 CDF -> 映射表 lut = round(255 * CDF / N)
#       -> 用 lut 查表得到新图像

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 画图要显示中文（Windows 一般是 SimHei，Linux 用后面的字体兜底）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读图
img = cv2.imread('test.jpg')

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def hist_eq(gray_in):
    """手动直方图均衡化，输入输出都是 uint8 灰度图"""
    # 统计每个灰度有多少个像素
    hist = np.bincount(gray_in.ravel(), minlength=256)

    # 累积分布：灰度 <= k 的像素一共有多少个
    cdf = hist.cumsum()

    # 从第一个出现的灰度开始算，减掉起点，这样最暗的地方会映射到 0
    start = np.nonzero(hist)[0][0]
    cdf0 = cdf[start]

    # 映射表：把累积分布拉到 0~255，要 round 一下再转 uint8
    lut = np.clip(np.round((cdf - cdf0) / (cdf[-1] - cdf0) * 255), 0, 255).astype(np.uint8)

    # 查表
    return lut[gray_in]


eq = hist_eq(gray)
eq_cv = cv2.equalizeHist(gray)

print("均衡前灰度: %d ~ %d, 均值 %.1f, 标准差 %.1f"
      % (gray.min(), gray.max(), gray.mean(), gray.std()))
print("均衡后灰度: %d ~ %d, 均值 %.1f, 标准差 %.1f"
      % (eq.min(), eq.max(), eq.mean(), eq.std()))
print("和 cv2.equalizeHist 的最大差异:", np.abs(eq.astype(int) - eq_cv.astype(int)).max())

# 四联图：均衡前后 + 各自的直方图
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].imshow(gray, cmap='gray')
axes[0, 0].set_title('均衡前', fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow(eq, cmap='gray')
axes[0, 1].set_title('均衡后（手写）', fontsize=14)
axes[0, 1].axis('off')

axes[1, 0].hist(gray.ravel(), bins=256, range=(0, 256), color='gray')
axes[1, 0].set_title('均衡前的直方图', fontsize=14)
axes[1, 0].set_xlabel('灰度值')
axes[1, 0].set_ylabel('像素个数')

axes[1, 1].hist(eq.ravel(), bins=256, range=(0, 256), color='gray')
axes[1, 1].set_title('均衡后的直方图', fontsize=14)
axes[1, 1].set_xlabel('灰度值')
axes[1, 1].set_ylabel('像素个数')

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/q4_histeq_gray.png', dpi=150, bbox_inches='tight')
plt.show()

# 彩色图：不能三个通道分别均衡（会偏色），先转 YCrCb 只处理亮度 Y
ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
# 只对亮度通道均衡化
ycc[:, :, 0] = hist_eq(ycc[:, :, 0])
img_eq_color = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)

# 四联图：原图 + 均衡后的彩色图
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(img_rgb)
axes[0].set_title('原图', fontsize=14)
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(img_eq_color, cv2.COLOR_BGR2RGB))
axes[1].set_title('只对亮度通道均衡后', fontsize=14)
axes[1].axis('off')

plt.tight_layout()
plt.savefig('figures/q4_histeq_color.png', dpi=150, bbox_inches='tight')
plt.show()

print("结果已保存到 figures/q4_histeq_gray.png 和 figures/q4_histeq_color.png")
