
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取图像
img = cv2.imread("img.png")

# 检查图像是否成功读取
if img is None:
    raise FileNotFoundError("没有找到图像，请检查图片路径！")

# 转换为灰度图，方便计算梯度
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. 定义 Sobel 算子的两个卷积核
# Gx：检测水平方向的灰度变化
Gx = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

# Gy：检测竖直方向的灰度变化
Gy = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# 3. 对图像进行卷积，计算两个方向的梯度
# 使用 filter2D 实现卷积计算
# ddepth=cv2.CV_32F 表示保留浮点数和负数结果
Ix = cv2.filter2D(gray.astype(np.float32), -1, Gx)
Iy = cv2.filter2D(gray.astype(np.float32), -1, Gy)

# 4. 计算梯度幅值
# 每个像素的梯度强度由水平和竖直梯度共同决定
magnitude = np.sqrt(Ix ** 2 + Iy ** 2)

# 5. 将梯度幅值归一化到 0~255，方便显示
magnitude_show = cv2.normalize(
    magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# 6. 分别处理两个方向的梯度，方便可视化
# 取绝对值是为了让负梯度也能显示出来
Ix_show = cv2.convertScaleAbs(Ix)
Iy_show = cv2.convertScaleAbs(Iy)

# 7. 显示结果
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Gray Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(Ix_show, cmap="gray")
plt.title("Sobel Gx")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(Iy_show, cmap="gray")
plt.title("Sobel Gy")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(magnitude_show, cmap="gray")
plt.title("Gradient Magnitude")
plt.axis("off")

plt.tight_layout()
plt.show()
