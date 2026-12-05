import argparse
from pathlib import Path

import cv2
import numpy as np

from utils import ROOT, SOBEL_X, SOBEL_Y, abs_to_uint8, imread, imwrite, show_images, to_uint8


def sobel_filter(gray):
    """用 3x3 Sobel 核计算 x / y 方向梯度。

    返回:
        gx, gy: 浮点梯度图
        magnitude: 梯度幅值
        direction: 梯度方向
    """
    gray_f = gray.astype(np.float32)

    # ddepth 用 CV_32F，避免负梯度被截断成 0
    gx = cv2.filter2D(gray_f, cv2.CV_32F, SOBEL_X)
    gy = cv2.filter2D(gray_f, cv2.CV_32F, SOBEL_Y)

    magnitude = np.hypot(gx, gy)

    # 方向用于后续 Canny 的 NMS
    direction = np.degrees(np.arctan2(gy, gx))
    direction[direction < 0] += 180

    return gx, gy, magnitude, direction


def main():
    parser = argparse.ArgumentParser()
    # 输入/输出路径
    parser.add_argument("--image", type=Path, default=ROOT / "images" / "111.png")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "task1_sobel.png")
    args = parser.parse_args()

    gray = imread(args.image, cv2.IMREAD_GRAYSCALE)
    gx, gy, magnitude, direction = sobel_filter(gray)

    mag_vis = to_uint8(magnitude)
    imwrite(ROOT / "results" / "task1_magnitude.png", mag_vis)

    show_images(
        [
            gray,
            abs_to_uint8(gx),
            abs_to_uint8(gy),
            mag_vis,
        ],
        [
            "Original",
            "Gx (|Sobel_x|)",
            "Gy (|Sobel_y|)",
            "Gradient magnitude",
        ],
        save_path=args.out,
        cols=2,
    )

    print(f"图像尺寸: {gray.shape}")
    print(f"梯度幅值范围: [{magnitude.min():.2f}, {magnitude.max():.2f}]")
    print(f"梯度方向范围: [{direction.min():.2f}, {direction.max():.2f}] 度")


if __name__ == "__main__":
    main()
