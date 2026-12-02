
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import deque

# ==============================
# 1. 读取图像
# ==============================

img = cv2.imread("img.png")

if img is None:
    raise FileNotFoundError("没有找到图像，请检查图片路径！")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ==============================
# 2. 高斯滤波
# ==============================

blur = cv2.GaussianBlur(gray, (5, 5), 1.4)


# ==============================
# 3. 计算梯度幅值和方向
# ==============================

# 使用 Sobel 算子计算 x、y 方向梯度
Ix = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
Iy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

# 计算梯度幅值
magnitude = np.sqrt(Ix ** 2 + Iy ** 2)

# 计算梯度方向，转换为角度
angle = np.rad2deg(np.arctan2(Iy, Ix))
angle = (angle + 180) % 180


# ==============================
# 4. 非极大值抑制（NMS）
# ==============================

def non_maximum_suppression(magnitude, angle):
    h, w = magnitude.shape
    result = np.zeros((h, w), dtype=np.float32)

    for y in range(1, h - 1):
        for x in range(1, w - 1):

            direction = angle[y, x]
            current = magnitude[y, x]

            # 根据梯度方向选择比较的两个邻居
            if (direction < 22.5) or (direction >= 157.5):
                neighbor1 = magnitude[y, x - 1]
                neighbor2 = magnitude[y, x + 1]

            elif direction < 67.5:
                neighbor1 = magnitude[y - 1, x + 1]
                neighbor2 = magnitude[y + 1, x - 1]

            elif direction < 112.5:
                neighbor1 = magnitude[y - 1, x]
                neighbor2 = magnitude[y + 1, x]

            else:
                neighbor1 = magnitude[y - 1, x - 1]
                neighbor2 = magnitude[y + 1, x + 1]

            # 当前像素是局部极大值时才保留
            if current >= neighbor1 and current >= neighbor2:
                result[y, x] = current

    return result


nms = non_maximum_suppression(magnitude, angle)


# ==============================
# 5. 双阈值处理
# ==============================

low_threshold = 50
high_threshold = 150

strong_value = 255
weak_value = 75

threshold_result = np.zeros(nms.shape, dtype=np.uint8)

strong_y, strong_x = np.where(nms > high_threshold)
weak_y, weak_x = np.where(
    (nms >= low_threshold) & (nms <= high_threshold)
)

threshold_result[strong_y, strong_x] = strong_value
threshold_result[weak_y, weak_x] = weak_value


# ==============================
# 6. 边缘连接（8连通）
# ==============================

def edge_tracking(image):
    h, w = image.shape
    result = np.zeros((h, w), dtype=np.uint8)

    # 找到所有强边缘像素
    queue = deque()

    strong_y, strong_x = np.where(image == strong_value)

    for y, x in zip(strong_y, strong_x):
        result[y, x] = strong_value
        queue.append((y, x))

    # 从强边缘出发，寻找相邻的弱边缘
    while queue:
        y, x = queue.popleft()

        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:

                ny = y + dy
                nx = x + dx

                if 0 <= ny < h and 0 <= nx < w:
                    if image[ny, nx] == weak_value and result[ny, nx] == 0:
                        result[ny, nx] = strong_value
                        queue.append((ny, nx))

    return result


edges_manual = edge_tracking(threshold_result)


# ==============================
# 7. 使用 OpenCV 内置 Canny 进行对照
# ==============================

edges_opencv = cv2.Canny(
    blur,
    low_threshold,
    high_threshold,
    L2gradient=True
)


# ==============================
# 8. 结果可视化
# ==============================

# 将梯度幅值、NMS结果转换到 0~255，方便显示
magnitude_show = cv2.normalize(
    magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

nms_show = cv2.normalize(
    nms, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# 创建输出文件夹
os.makedirs("images/output", exist_ok=True)

# 保存各个阶段的处理结果
cv2.imwrite("images/output/canny_gray.png", gray)
cv2.imwrite("images/output/canny_blur.png", blur)
cv2.imwrite("images/output/canny_magnitude.png", magnitude_show)
cv2.imwrite("images/output/canny_nms.png", nms_show)
cv2.imwrite("images/output/canny_threshold.png", threshold_result)
cv2.imwrite("images/output/canny_manual.png", edges_manual)
cv2.imwrite("images/output/canny_opencv.png", edges_opencv)

# 显示八个阶段的结果
plt.figure(figsize=(14, 9))

images = [
    gray,
    blur,
    magnitude_show,
    nms_show,
    threshold_result,
    edges_manual,
    edges_opencv
]

titles = [
    "Original Gray Image",
    "Gaussian Blur",
    "Gradient Magnitude",
    "Non-Maximum Suppression",
    "Double Threshold",
    "Manual Canny",
    "OpenCV Canny"
]

for i in range(len(images)):
    plt.subplot(2, 4, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
