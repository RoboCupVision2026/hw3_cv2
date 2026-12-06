import cv2
import numpy as np
import matplotlib.pyplot as plt

#读图
img = cv2.imread('picture.jpg', 0)

#手动实现直方图均衡化
#1.计算图像的总像素数
total_pixels = img.shape[0] * img.shape[1]

#2.统计原始图像的直方图
# np.bincount：统计图里 0~255 每个亮度出现的次数
hist = np.bincount(img.flatten(), minlength=256)

#3.计算每个灰度级的概率
prob = hist / total_pixels

#4.计算累积分布函数 (CDF)，实现累积分布函数
cdf = np.cumsum(prob)

#5.映射到 0~255 的灰度级
mapping = np.round(cdf * 255).astype(np.uint8)

#6.根据映射表，把原图变成均衡化后的新图
equalized_img = mapping[img]

#可视化展示
plt.figure(figsize=(16, 10))

#原图
plt.subplot(2, 2, 1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')
plt.axis('off')

#原图的直方图
plt.subplot(2, 2, 2)
plt.hist(img.flatten(), 256, range=(0, 256), color='r')
plt.title("Original Histogram")

#均衡化后的图
plt.subplot(2, 2, 3)
plt.title("Equalized Image")
plt.imshow(equalized_img, cmap='gray')
plt.axis('off')

#均衡化后的直方图
plt.subplot(2, 2, 4)
plt.hist(equalized_img.flatten(), 256, range=(0, 256), color='g')
plt.title("Equalized Histogram")

plt.tight_layout()
plt.show()
