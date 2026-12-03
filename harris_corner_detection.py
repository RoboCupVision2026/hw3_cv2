import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def local_maxima(response):
    """仅保留 3×3 邻域内的响应极大值，避免相邻像素重复标记。"""
    padded = np.pad(response, 1, mode="constant", constant_values=-np.inf)
    neighborhood_max = np.full_like(response, -np.inf)
    for row in range(3):
        for column in range(3):
            neighborhood_max = np.maximum(
                neighborhood_max,
                padded[row : row + response.shape[0], column : column + response.shape[1]],
            )
    return response == neighborhood_max


def harris_manual(gray, threshold_ratio=0.01, k=0.04):
    """用 OpenCV 计算梯度和平滑，其余步骤手写计算 Harris 响应与角点。"""
    image = gray.astype(np.float32) / 255.0
    # 使用 OpenCV Sobel 计算图像梯度。
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)

    # 平滑梯度乘积，得到结构张量的三个分量。
    xx = cv2.GaussianBlur(dx * dx, (5, 5), sigmaX=1.0)
    yy = cv2.GaussianBlur(dy * dy, (5, 5), sigmaX=1.0)
    xy = cv2.GaussianBlur(dx * dy, (5, 5), sigmaX=1.0)

    # 角点相应函数R = det(M) - k * trace(M)^2；
    response = xx * yy - xy * xy - k * (xx + yy) ** 2
    max_response = float(response.max())
    if max_response <= 0:
        raise ValueError("手写 Harris 响应没有正值，无法提取角点。")
    corners = (response >= threshold_ratio * max_response) & local_maxima(response)
    return response, corners


def harris_opencv(gray, threshold_ratio=0.01):
    """调用 OpenCV 的 Harris 实现，并以相同的相对阈值和局部极大值筛选。"""
    response = cv2.cornerHarris(
        np.float32(gray), blockSize=2, ksize=3, k=0.04
    )
    max_response = float(response.max())
    if max_response <= 0:
        raise ValueError("OpenCV Harris 响应没有正值，无法提取角点。")
    corners = (response >= threshold_ratio * max_response) & local_maxima(response)
    return response, corners


def main():
    # 默认读取脚本同目录的 test_5.jpg，也可以通过命令行传入其他图片路径。
    parser = argparse.ArgumentParser(description="手写 Harris 角点检测及 OpenCV 对比")
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("test_5.jpg"),
        help="待检测图像路径（默认：脚本同目录的 test_5.jpg）",
    )
    args = parser.parse_args()

    # OpenCV 负责读取图片与灰度转换；角点计算分别由手写实现和 OpenCV 完成。
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像：{args.image}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, manual_corners = harris_manual(gray)
    _, opencv_corners = harris_opencv(gray)

    # Matplotlib 展示原图和两种检测结果，角点位置按 (x, y) 绘制。
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Original image")

    for axis, corners, title, color in (
        (axes[1], manual_corners, "Manual Harris", "red"),
        (axes[2], opencv_corners, "OpenCV Harris", "cyan"),
    ):
        rows, columns = np.nonzero(corners)
        axis.imshow(rgb)
        axis.scatter(columns, rows, s=12, c=color, marker=".", linewidths=0)
        axis.set_title(f"{title} ({len(columns)} corners)")

    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"Harris corner detection")
    plt.show()


if __name__ == "__main__":
    main()
