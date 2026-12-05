"""
1. 高斯滤波
2. Sobel 求 Ix、Iy
3. 计算 Ix^2、Iy^2、Ix*Iy
4. 对三个乘积图再做高斯滤波
5. 构造二阶矩矩阵 M，计算响应 R = det(M) - k * trace(M)^2
6. 阈值 + 局部非极大值抑制
7. 在原图上画出角点
8. 对比不同窗口大小（sigma）的检测效果
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from utils import ROOT, SOBEL_X, SOBEL_Y, imread, imwrite, show_images, to_uint8


def harris_response(gray, sigma=1.4, k=0.04):
    """计算每个像素的 Harris 响应 R"""
    # 1. 平滑
    blur = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)

    # 2. 一阶差分
    ix = cv2.filter2D(blur, cv2.CV_32F, SOBEL_X)
    iy = cv2.filter2D(blur, cv2.CV_32F, SOBEL_Y)

    # 3~4. 乘积后做高斯加权
    ixx = cv2.GaussianBlur(ix * ix, (0, 0), sigma)
    iyy = cv2.GaussianBlur(iy * iy, (0, 0), sigma)
    ixy = cv2.GaussianBlur(ix * iy, (0, 0), sigma)

    # 5. 二阶矩矩阵 M = [[ixx, ixy], [ixy, iyy]]
    det_m = ixx * iyy - ixy * ixy
    trace_m = ixx + iyy
    response = det_m - k * trace_m * trace_m

    return response


def detect_corners(response, threshold_ratio=0.01, nms_size=3):
    """阈值 + 局部极大值抑制，返回角点坐标 (xs, ys)。"""
    max_response = float(response.max())
    if max_response <= 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # 3x3邻域最大值
    kernel = np.ones((nms_size, nms_size), dtype=np.float32)
    local_max = cv2.dilate(response, kernel)

    threshold = max_response * threshold_ratio
    mask = (response >= threshold) & (response >= local_max)
    ys, xs = np.where(mask)
    return xs, ys


def draw_corners(gray, xs, ys, radius=3):
    """在灰度图上用红圈标出角点，返回 RGB 图"""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for x, y in zip(xs, ys):
        cv2.circle(vis, (int(x), int(y)), radius, (255, 0, 0), 1)
    return vis


def main():
    parser = argparse.ArgumentParser()
    # 输入图片
    parser.add_argument("--image", type=Path, default=ROOT / "images" / "111.png")
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 3.0],
        help="对比的窗口大小（高斯 sigma）",
    )
    parser.add_argument("--k", type=float, default=0.04)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.01,
        help="响应阈值 = threshold * R.max()",
    )
    parser.add_argument("--nms", type=int, default=3)
    # 输出图片
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "task3_harris.png")
    args = parser.parse_args()

    gray = imread(args.image, cv2.IMREAD_GRAYSCALE)

    images = [gray]
    titles = ["Original"]

    for sigma in args.sigmas:
        response = harris_response(gray, sigma=sigma, k=args.k)
        xs, ys = detect_corners(response, args.threshold, args.nms)
        images.append(draw_corners(gray, xs, ys))
        titles.append(f"sigma={sigma:g}, corners={len(xs)}")

        if sigma == args.sigmas[0]:
            imwrite(ROOT / "results" / "task3_response.png", to_uint8(response))

    show_images(images, titles, save_path=args.out, cols=2)

    print(f"对比的 sigma: {args.sigmas}")
    print(f"k={args.k}, threshold={args.threshold}, nms={args.nms}")


if __name__ == "__main__":
    main()
