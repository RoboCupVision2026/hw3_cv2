# 第一题：Sobel 梯度算子
# python src/task1_sobel.py [--image 图片路径]

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import setup_plot, sobel_gradient, to_uint8

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    args = parser.parse_args()

    setup_plot()
    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(args.image)

    # 先拿自己写的 Sobel 算 Gx、Gy，再由它们得到幅值和方向
    gx, gy, magnitude, angle = sobel_gradient(image)

    # opencv 结果对照
    cv_gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_DEFAULT)
    cv_gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_DEFAULT)
    cv_mag = cv2.magnitude(cv_gx, cv_gy)
    diff_all = np.abs(magnitude - cv_mag).max()
    # 边界差异来自补边方式不同（edge / reflect），只比较内部
    diff_inner = np.abs(magnitude[3:-3, 3:-3] - cv_mag[3:-3, 3:-3]).max()
    print(f"与 cv2.Sobel 幅值差异：全图 {diff_all:.6f}，内部 {diff_inner:.6f}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    panels = [
        (axes[0, 0], image, "原图 (gray)", "gray"),
        (axes[0, 1], to_uint8(gx), "手动 Gx (水平边缘)", "gray"),
        (axes[0, 2], to_uint8(gy), "手动 Gy (垂直边缘)", "gray"),
        (axes[1, 0], to_uint8(magnitude), "手动梯度幅值", "gray"),
        (axes[1, 1], to_uint8(cv_mag), "cv2.Sobel 幅值 (对照)", "gray"),
        (axes[1, 2], to_uint8(angle), "梯度方向 (0~180°)", "hsv"),
    ]
    for ax, data, title, cmap in panels:
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("任务 1：Sobel 梯度算子", fontsize=14)
    fig.tight_layout()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "task1_sobel.png"
    fig.savefig(out, bbox_inches="tight")
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
