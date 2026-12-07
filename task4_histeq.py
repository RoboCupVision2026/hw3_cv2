# 第四题：手动实现直方图均衡化
# python src/task4_histeq.py [--image 图片路径]

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import setup_plot

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def histogram_equalization(gray):
    # 直方图 -> PDF -> CDF -> 映射表 -> 查找表替换
    gray = np.asarray(gray, dtype=np.uint8)

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)

    pdf = hist / gray.size

    cdf = np.cumsum(pdf)

    lut = np.round(255 * cdf).astype(np.uint8)

    equalized = lut[gray]
    return equalized, hist, lut


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(args.image)

    equalized, hist_before, lut = histogram_equalization(gray)
    hist_after = np.bincount(equalized.ravel(), minlength=256)

    # opencv 对照
    cv_equalized = cv2.equalizeHist(gray)
    diff = np.abs(equalized.astype(int) - cv_equalized.astype(int)).max()
    print(f"手动实现与 cv2.equalizeHist 的最大像素差异: {diff}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title(f"原图 (灰度 {gray.min()}~{gray.max()})")

    axes[0, 1].imshow(equalized, cmap="gray")
    axes[0, 1].set_title(f"手动均衡后 (灰度 {equalized.min()}~{equalized.max()})")

    axes[0, 2].imshow(cv_equalized, cmap="gray")
    axes[0, 2].set_title("cv2.equalizeHist 对照")

    axes[1, 0].plot(hist_before, label="均衡前")
    axes[1, 0].plot(hist_after, label="均衡后", alpha=0.8)
    axes[1, 0].set_title("灰度直方图对比")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(lut, label="手动映射曲线")
    axes[1, 1].set_title("CDF 映射曲线")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].set_ylim(0, 255)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # 差 8 个灰度级：opencv 用 float32 累积 CDF，这里用 float64
    note = axes[1, 2]
    note.axis("off")
    note.text(0.02, 0.95,
              f"与 OpenCV 最大像素差异: {diff}",
              transform=note.transAxes, va="top", fontsize=11)

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2]):
        ax.axis("off")
    fig.suptitle("任务 4：手动实现直方图均衡化", fontsize=14)
    fig.tight_layout()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "task4_histeq.png"
    fig.savefig(out, bbox_inches="tight")
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
