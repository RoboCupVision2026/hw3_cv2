from pathlib import Path
from collections import deque

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def non_maximum_suppression(M, direction):
    h, w = M.shape
    result = np.zeros((h, w), dtype = np.float64)

    # 1. 将梯度方向换算为角度，相反方向共用一组邻点
    angle = np.rad2deg(direction) % 180

    # 2. 将角度归入四个方向之一，沿梯度方向选取前后两个邻点
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            theta = angle[i, j]
            value = M[i, j]

            if theta < 22.5 or theta >= 157.5:
                p = M[i, j - 1]
                q = M[i, j + 1]
            elif theta < 67.5:
                p = M[i - 1, j - 1]
                q = M[i + 1, j + 1]
            elif theta < 112.5:
                p = M[i - 1, j]
                q = M[i + 1, j]
            else:
                p = M[i - 1, j + 1]
                q = M[i + 1, j - 1]

            # 3. 只保留幅值为正且不小于两侧邻点的像素
            if value > 0 and value >= max(p, q):
                result[i, j] = value
    return result

def hysteresis_threshold(img, low, high):
    h, w = img.shape
    result = np.zeros((h, w), dtype = np.uint8)

    # 1. 用高、低阈值区分强边缘和待确认的弱边缘
    strong = img >= high
    weak = (img >= low) & (img < high)
    queue = deque()

    # 2. 标记所有强边缘，作为后续搜索的起点
    for i in range(h):
        for j in range(w):
            if strong[i, j]:
                result[i, j] = 255
                queue.append((i, j))

    directions = [
        (-1, -1), (-1, 0), (-1, -1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    # 3. 沿八邻域继续追踪弱边缘，与强边缘连通的整条链都保留
    while queue:
        x, y = queue.popleft()
        for dx, dy in directions:
            nx = x + dx
            ny = y + dy
            if not (0 <= nx < h and 0 <= ny < w):
                continue
            if weak[nx, ny] and result[nx, ny] == 0:
                result[nx, ny] = 255
                queue.append((nx, ny))

    return result

def canny(img, low = 50, high = 150):
    # 1. 使用高斯滤波平滑图像，减小噪声对梯度的影响
    blur = cv2.GaussianBlur(img, (5, 5), 1.4)

    # 2. 使用 Sobel 算子计算两个方向的梯度，再求幅值和方向
    Ix = cv2.Sobel(blur, cv2.CV_64F, 1, 0)
    Iy = cv2.Sobel(blur, cv2.CV_64F, 0, 1)
    M = np.sqrt(Ix ** 2 + Iy ** 2)
    direction = np.arctan2(Iy, Ix)

    # 3. 沿梯度方向进行非极大值抑制，细化边缘
    nms = non_maximum_suppression(M, direction)

    # 4. 使用双阈值连接边缘，得到二值边缘图
    edges = hysteresis_threshold(nms, low, high)
    return blur, M, nms, edges

img = data.camera()

blur, M, nms, edges = canny(img)

plt.figure(figsize = (15, 9))

images = [
    (img, "Original Image"),
    (blur, "Gaussian Blur"),
    (M, "Gradient Magnitude"),
    (nms, "Non-Maximum Suppression"),
    (edges, "Canny Edge Detection")
]

for i, (image, title) in enumerate(images):
    plt.subplot(2, 3, i + 1)
    plt.imshow(image, cmap = "gray")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok = True)
plt.savefig(output_dir / "canny.png")
plt.show()
