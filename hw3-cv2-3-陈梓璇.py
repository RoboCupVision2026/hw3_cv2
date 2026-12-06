import cv2
import numpy as np
import matplotlib.pyplot as plt

#1.读图转为灰度图
img = cv2.imread('picture.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#2.Harris 检测，特征点对亮度很敏感，通常需要把数据转成 float32 类型
gray = np.float32(gray)

#3.调用 OpenCV 的 Harris 函数
# 参数：图像, 窗口大小(blockSize=2), Sobel孔径大小(ksize=3), 自由参数(k=0.04)
dst = cv2.cornerHarris(gray, 2, 3, 0.04)

#4.让图上把角点呈现得更明显
dst = cv2.dilate(dst, None)

#5.设定阈值，找出角点
#dst.max() 是算出最亮的那个角点的响应值。
#设定：只要响应值大于最大值的 10%（0.1），就认为它是角点
threshold = 0.1 * dst.max()

#6.可视化：在原图上，把大于阈值的角点画成红色圆圈
#np.where：找出所有大于阈值的像素坐标 (y, x)
corners_y, corners_x = np.where(dst > threshold)

#(x, y)圆心，圈的大小设为 5，线宽设为 2，(0, 255)是红色
for y, x in zip(corners_y, corners_x):
    cv2.circle(img, (x, y), 5, (0, 0, 255), 2)

#7.可视化展示
plt.figure(figsize=(15, 6))

#展示原图
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

#展示 Harris 响应值热力图（R值越大越亮）
plt.subplot(1, 2, 2)
plt.title("Harris Response")
plt.imshow(dst, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
