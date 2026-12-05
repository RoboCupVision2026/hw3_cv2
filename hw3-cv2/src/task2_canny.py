"""
1. 高斯滤波去噪
2. Sobel 求梯度幅值和方向
3. 沿梯度方向做非极大值抑制（NMS）
4. 双阈值划分强 / 弱边缘
5. 从强边缘出发，用 8 邻域连接弱边缘（hysteresis）
6. 与 cv2.Canny 的结果做对照
"""

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from utils import ROOT, SOBEL_X, SOBEL_Y, imread, show_images, to_uint8


def gradient(blur):
    """计算梯度幅值和方向"""
    blur_f = blur.astype(np.float32)
    gx = cv2.filter2D(blur_f, cv2.CV_32F, SOBEL_X)
    gy = cv2.filter2D(blur_f, cv2.CV_32F, SOBEL_Y)

    magnitude = np.hypot(gx, gy)
    direction = np.degrees(np.arctan2(gy, gx))
    direction[direction < 0] += 180
    return magnitude, direction


def non_max_suppression(magnitude, direction):
    """沿梯度方向前后比较，只保留局部最大值"""
    h, w = magnitude.shape
    suppressed = np.zeros_like(magnitude, dtype=np.float32)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            angle = direction[i, j]

            # 把连续方向量化成 0 / 45 / 90 / 135 四类
            if angle < 22.5 or angle >= 157.5:          # 水平方向
                q, r = magnitude[i, j + 1], magnitude[i, j - 1]
            elif angle < 67.5:                          # 45 度
                q, r = magnitude[i - 1, j + 1], magnitude[i + 1, j - 1]
            elif angle < 112.5:                         # 垂直方向
                q, r = magnitude[i - 1, j], magnitude[i + 1, j]
            else:                                       # 135 度
                q, r = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]

            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                suppressed[i, j] = magnitude[i, j]

    return suppressed


def double_threshold(nms, low_ratio, high_ratio):
    """按最大幅值的比例划分强边缘和弱边缘"""
    high = float(nms.max()) * high_ratio
    low = float(nms.max()) * low_ratio
    strong = nms >= high
    weak = (nms >= low) & (nms < high)
    return strong, weak, low, high


def hysteresis(strong, weak):
    """从强边缘出发，把 8 邻域内连通的弱边缘保留为最终边缘"""
    h, w = strong.shape
    edge = strong.copy()
    queue = deque(map(tuple, np.argwhere(strong)))

    while queue:
        y, x = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and weak[ny, nx] and not edge[ny, nx]:
                    edge[ny, nx] = True
                    queue.append((ny, nx))

    return edge


def main():
    parser = argparse.ArgumentParser()
    # 输入图片
    parser.add_argument("--image", type=Path, default=ROOT / "images" / "111.png")
    parser.add_argument("--sigma", type=float, default=1.4)
    parser.add_argument("--low", type=float, default=0.05)
    parser.add_argument("--high", type=float, default=0.15)
    # 输出图片
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "task2_canny.png")
    args = parser.parse_args()

    gray = imread(args.image, cv2.IMREAD_GRAYSCALE)

    #1.高斯滤波
    blur = cv2.GaussianBlur(gray, (0, 0), args.sigma)

    #2.梯度
    magnitude, direction = gradient(blur)

    #3.非极大值抑制
    nms = non_max_suppression(magnitude, direction)

    #4.双阈值
    strong, weak, low, high = double_threshold(nms, args.low, args.high)

    #5.边缘连接
    edges = hysteresis(strong, weak)
    edge_vis = edges.astype(np.uint8) * 255

    #展示双阈值结果
    candidate = np.zeros_like(gray, dtype=np.uint8)
    candidate[weak] = 128
    candidate[strong] = 255

    #6.OpenCV自带Canny作为对照
    cv_edges = cv2.Canny(blur, low, high)

    show_images(
        [
            gray,
            blur,
            to_uint8(magnitude),
            to_uint8(nms),
            candidate,
            edge_vis,
            cv_edges,
        ],
        [
            "Original",
            f"Gaussian (sigma={args.sigma})",
            "Gradient magnitude",
            "NMS",
            f"Double threshold\n(low={low:.1f}, high={high:.1f})",
            "Hysteresis / final edges",
            "cv2.Canny reference",
        ],
        save_path=args.out,
        cols=4,
    )

    print(f"低阈值: {low:.2f}, 高阈值: {high:.2f}")
    print(f"强边缘像素: {int(strong.sum())}, 弱边缘像素: {int(weak.sum())}")
    print(f"最终边缘像素: {int(edges.sum())}")


if __name__ == "__main__":
    main()
