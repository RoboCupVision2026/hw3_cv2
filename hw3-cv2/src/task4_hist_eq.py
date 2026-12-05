import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils import ROOT, imread, imwrite


def histogram_equalization(gray):
    """手动实现灰度图直方图均衡化"""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)

    # CDF 的最小非零值
    cdf_min = cdf[hist > 0][0]
    total = float(gray.size)

    if total == cdf_min:
        return gray.copy()

    lut = (cdf - cdf_min) / (total - cdf_min) * 255.0
    lut = np.clip(np.round(lut), 0, 255).astype(np.uint8)
    return lut[gray]


def main():
    parser = argparse.ArgumentParser()
    # 输入图片
    parser.add_argument("--image", type=Path, default=ROOT / "images" / "111.png")
    # 输出图片
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "task4_hist_eq.png")
    args = parser.parse_args()

    gray = imread(args.image, cv2.IMREAD_GRAYSCALE)

    # 手动实现 + OpenCV 对照
    manual = histogram_equalization(gray)
    cv_result = cv2.equalizeHist(gray)

    # 单独保存均衡化后的图片
    imwrite(ROOT / "results" / "task4_equalized.png", manual)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))

    panels = [
        (gray, "Original"),
        (manual, "Manual equalization"),
        (cv_result, "cv2.equalizeHist"),
    ]

    for col, (img, title) in enumerate(panels):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(title)
        axes[0, col].axis("off")

        axes[1, col].hist(img.ravel(), bins=256, range=(0, 256), color="steelblue")
        axes[1, col].set_title(f"Histogram - {title}", fontsize=10)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Gray level")
        axes[1, col].set_ylabel("Count")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"原图均值/标准差:     {gray.mean():.2f} / {gray.std():.2f}")
    print(f"手动均衡化均值/标准差: {manual.mean():.2f} / {manual.std():.2f}")
    print(f"cv2 均衡化均值/标准差: {cv_result.mean():.2f} / {cv_result.std():.2f}")


if __name__ == "__main__":
    main()
