from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def non_maximum_suppression(R, threshold, size = 7):
    h, w = R.shape
    r = size // 2

    result = np.zeros((h, w), dtype = bool)
    suppressed = np.zeros((h, w), dtype = bool)

    local_max = cv2.dilate(
        R, np.ones((3, 3), dtype = np.uint8)
    )

    points = np.argwhere(
        (R > threshold) & (R == local_max)
    )

    points = sorted(
        points,
        key = lambda p: R[p[0], p[1]],
        reverse = True
    )

    for i, j in points:
        if suppressed[i, j]:
            continue
        result[i, j] = True
        suppressed[
            max(0, i - r) : min(h, i + r + 1),
            max(0, j - r) : min(w, j + r + 1)
        ] = True

    return result

def harris(img, window_size = 5, alpha = 0.04):
    img = img.astype(np.float64) / 255.0

    # 1. 使用小方差高斯滤波
    blur = cv2.GaussianBlur(img, (3, 3), 0.8)

    # 2. 计算图像梯度
    Ix = cv2.Sobel(blur, cv2.CV_64F, 1, 0)
    Iy = cv2.Sobel(blur, cv2.CV_64F, 0, 1)

    # 3. 计算梯度乘积
    Ixx = Ix ** 2
    Iyy = Iy ** 2
    Ixy = Ix * Iy

    # 4. 对梯度乘积进行高斯加权
    A = cv2.GaussianBlur(
        Ixx, (window_size, window_size), 0
    )
    B = cv2.GaussianBlur(
        Ixy, (window_size, window_size), 0
    )
    C = cv2.GaussianBlur(
        Iyy, (window_size, window_size), 0
    )

    # 5. 计算矩阵的行列式和迹
    det = A * C - B ** 2
    trace = A + C

    # 6. 计算 Harris 响应函数
    R = det - alpha * trace ** 2

    # 7. 设置正阈值
    threshold = max(0, 0.01 * R.max())

    # 8. 非极大值抑制
    corners = non_maximum_suppression(R, threshold)
    
    return R, corners

def draw_corners(img, corners):
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    ys, xs = np.where(corners)

    for x, y in zip(xs, ys):
        cv2.circle(
            result, (int(x), int(y)),
            3, (255, 0, 0), -1
        )

    return result

img = data.checkerboard()
R, corners = harris(img, window_size = 5)
result = draw_corners(img, corners)
plt.figure(figsize = (15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")

plt.subplot(1, 3, 2)
plt.imshow(R, cmap="gray")
plt.title("Harris Response")

plt.subplot(1, 3, 3)
plt.imshow(result)
plt.title("Harris Corner Detection")

plt.tight_layout()
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok = True)
plt.savefig(output_dir / "harris.png")
plt.show()

plt.figure(figsize=(15, 5))

for i, size in enumerate([3, 5, 9]):
    R, corners = harris(img, window_size=size)

    result = draw_corners(img, corners)

    plt.subplot(1, 3, i + 1)
    plt.imshow(result)
    plt.title(
        f"Window: {size}x{size}\n"
        f"Corners: {np.sum(corners)}"
    )
    plt.axis("off")

plt.tight_layout()
plt.savefig(output_dir / "harris_windows.png")
plt.show()
