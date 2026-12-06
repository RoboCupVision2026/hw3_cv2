import cv2
import numpy as np
import matplotlib.pyplot as plt

#1.读取图像（以灰度模式读取）
img= cv2.imread('picture.jpg', 0)

#2.定义Sobel算子的卷积核
#sobel_x 用于检测垂直边缘
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])
#sobel_y 用于检测水平边缘
sobel_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]])

#3.使用cv2.filter2D进行卷积操作
gradient_x = cv2.filter2D(img, cv2.CV_64F, sobel_x)
gradient_y = cv2.filter2D(img, cv2.CV_64F, sobel_y)


#4.计算梯度幅值（勾股）
gradient_magnitude = np.sqrt(gradient_x**2 +gradient_y**2)

#5.数据归一化
gradient_x_abs = cv2.normalize(gradient_x, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
gradient_y_abs = cv2.normalize(gradient_y, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

#6.使用matplotlib可视化结果
plt.figure(figsize=(15, 5))

plt.subplot(1, 4, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')

#绘制Sobel X结果
plt.subplot(1, 4, 2)
plt.title("Sobel X (Vertical Edges)")
plt.imshow(gradient_x, cmap='gray')

#绘制Sobel Y结果        
plt.subplot(1, 4, 3)
plt.title("Sobel Y (Horizontal Edges)")
plt.imshow(gradient_y, cmap='gray')

#绘制总幅值结果
plt.subplot(1, 4, 4)
plt.title("Gradient Magnitude")
plt.imshow(gradient_magnitude, cmap='gray')

plt.tight_layout()
plt.show()
