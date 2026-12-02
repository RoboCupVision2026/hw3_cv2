
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. 读取图像
img = cv2.imread("img.png")

if img is None:
    raise FileNotFoundError("没有找到图像，请检查图片路径！")

# 转换为灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. 计算原图的灰度直方图
hist = np.bincount(gray.ravel(), minlength=256)

# 3. 计算每个灰度值出现的概率
prob = hist / gray.size

# 4. 计算累积分布函数（CDF）
cdf = np.cumsum(prob)

# 5. 根据CDF建立灰度映射表
mapping = np.round(cdf * 255).astype(np.uint8)

# 6. 根据映射表进行灰度变换
equalized = mapping[gray]

# 7. 计算均衡化后图像的直方图
hist_equalized = np.bincount(
    equalized.ravel(), minlength=256
)

# 8. 保存结果
os.makedirs("images/output", exist_ok=True)

cv2.imwrite("images/output/histogram_gray.png", gray)
cv2.imwrite("images/output/histogram_equalized.png", equalized)

# 9. 可视化结果
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Gray Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.bar(range(256), hist, width=1)
plt.title("Original Histogram")
plt.xlabel("Gray Level")
plt.ylabel("Pixel Count")

plt.subplot(2, 2, 4)
plt.bar(range(256), hist_equalized, width=1)
plt.title("Equalized Histogram")
plt.xlabel("Gray Level")
plt.ylabel("Pixel Count")

plt.tight_layout()
plt.show()
