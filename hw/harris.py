import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. 读取图像
img = cv2.imread("img.png")

if img is None:
    raise FileNotFoundError("没有找到图像，请检查图片路径！")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0.5)

# 2. 计算图像梯度
Ix = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
Iy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

# 3. 计算三个梯度乘积
Ix2 = Ix ** 2
Iy2 = Iy ** 2
Ixy = Ix * Iy

# 4. 对三个梯度乘积进行高斯加权
A = cv2.GaussianBlur(Ix2, (5, 5), 1)
C = cv2.GaussianBlur(Iy2, (5, 5), 1)
B = cv2.GaussianBlur(Ixy, (5, 5), 1)

# 5. 计算 Harris 响应值
alpha = 0.04

det_M = A * C - B ** 2
trace_M = A + C

R = det_M - alpha * (trace_M ** 2)

# 6. 非极大值抑制，筛选角点
# 使用膨胀操作获得每个像素邻域内的最大响应值
R_dilate = cv2.dilate(R, np.ones((3, 3), np.uint8))

# 设置角点响应阈值
threshold = 0.01 * R.max()

# 只保留局部最大值且超过阈值的像素
corner_mask = (R == R_dilate) & (R > threshold)

# 获取角点坐标
corner_y, corner_x = np.where(corner_mask)

# 7. 在原图上标记角点
result = img.copy()

for x, y in zip(corner_x, corner_y):
    cv2.circle(result, (x, y), 3, (0, 0, 255), -1)

# 8. 处理结果，方便显示
magnitude = np.sqrt(Ix ** 2 + Iy ** 2)

magnitude_show = cv2.normalize(
    magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

R_show = cv2.normalize(
    R, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# 9. 保存结果
os.makedirs("images/output", exist_ok=True)

cv2.imwrite("images/output/harris_gray.png", gray)
cv2.imwrite("images/output/harris_gradient.png", magnitude_show)
cv2.imwrite("images/output/harris_response.png", R_show)
cv2.imwrite("images/output/harris_result.png", result)

# 10. 可视化
plt.figure(figsize=(14, 8))

images = [
    gray,
    magnitude_show,
    R_show,
    cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
]

titles = [
    "Original Gray Image",
    "Gradient Magnitude",
    "Harris Response",
    "Harris Corners"
]

for i in range(len(images)):
    plt.subplot(2, 2, i + 1)

    if i == 3:
        plt.imshow(images[i])
    else:
        plt.imshow(images[i], cmap="gray")

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()