import cv2
import numpy as np
import matplotlib.pyplot as plt

#读图转灰度图
img = cv2.imread('picture.jpg', 0)

#1.高斯滤波
blurred = cv2.GaussianBlur(img, (5, 5), 1.4)

#2.计算梯度幅值和方向（Sobel算子）
#sobel_x 用于检测垂直边缘
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])
#sobel_y 用于检测水平边缘
sobel_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]])
gradient_x = cv2.filter2D(img, cv2.CV_64F, sobel_x)
gradient_y = cv2.filter2D(img, cv2.CV_64F, sobel_y)

gradient_magnitude = np.sqrt(gradient_x**2 +gradient_y**2)

angle = np.arctan2(gradient_x, gradient_y) * 180. / np.pi
angle[angle < 0] += 180

#幅值归一化到0-255用于可视化
magnitude_display = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

#3.NMS：把粗边缘变成细线
nms = np.zeros_like(gradient_magnitude)
for i in range(1, gradient_magnitude.shape[0]-1):
    for j in range(1, gradient_magnitude.shape[1]-1):
        q = 255
        r = 255
        #根据梯度方向，对比对应两个邻居
        if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
            q = gradient_magnitude[i, j+1]
            r = gradient_magnitude[i, j-1]
        elif (22.5 <= angle[i,j] < 67.5):
            q = gradient_magnitude[i+1, j-1]
            r = gradient_magnitude[i-1, j+1]
        elif (67.5 <= angle[i,j] < 112.5):
            q = gradient_magnitude[i+1, j]
            r = gradient_magnitude[i-1, j]
        elif (112.5 <= angle[i,j] < 157.5):
            q = gradient_magnitude[i-1, j-1]
            r = gradient_magnitude[i+1, j+1]

        #如果当前像素比两个邻居都大，保留；否则抹零
        if (gradient_magnitude[i,j] >= q) and(gradient_magnitude[i,j] >= r):
            nms[i,j] = gradient_magnitude[i,j]
        else:
            nms[i,j] = 0

nms_display = cv2.normalize(nms, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

#4.双阀值连接
final_edges = cv2.Canny(blurred, 50, 150)

#可视化展示
plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
plt.title("1. Gradient Magnitude")
plt.imshow(magnitude_display, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.title("2. NMS(Thinned)")
plt.imshow(nms_display, cmap='gray')
plt.axis('off')
       
plt.subplot(1, 4, 3)
plt.title("3. Final Canny (Thresh 50,150)")
plt.imshow(final_edges, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.title("Original Blurred")
plt.imshow(blurred, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()

