"""任务 1：手写 Sobel 梯度算子并对结果做可视化。

用法：
    python src/task1_sobel.py
    python src/task1_sobel.py --image data/xjtu_gate.png

核心的 Gx、Gy、幅值和方向全部由 ``common.sobel_gradient`` 手工计算；
``cv2.Sobel`` 只用于最后的逐像素对照，不参与手动结果。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import setup_plot, signed_to_uint8, sobel_gradient, to_uint8

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="手写 Sobel 梯度算子")
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{args.image}")

    # 1. 手写 Sobel：Gx、Gy、幅值、方向
    gx, gy, magnitude, angle = sobel_gradient(gray)

    # 2. OpenCV 对照。使用相同的 BORDER_REFLECT_101 边界条件，
    #    这样两套实现的 Gx/Gy 在边界处也应当完全一致。
    border = cv2.BORDER_REFLECT_101
    cv_gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=border)
    cv_gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, borderType=border)
    cv_mag = cv2.magnitude(cv_gx, cv_gy)

    diff_gx = float(np.abs(gx - cv_gx).max())
    diff_gy = float(np.abs(gy - cv_gy).max())
    diff_mag = float(np.abs(magnitude - cv_mag).max())
    print(f"与 cv2.Sobel 的最大绝对误差：Gx={diff_gx:.6g}, Gy={diff_gy:.6g}, "
          f"幅值={diff_mag:.6g}")

    # 3. 可视化。Gx/Gy 以 0 为中心显示，幅值和 cv2 对照使用相同的拉伸方式。
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.0))
    panels = [
        (axes[0, 0], gray, "原图（灰度）", "gray", (0, 255)),
        (axes[0, 1], signed_to_uint8(gx),
         "手动 Gx（x 方向梯度，突出竖直边缘）", "gray", (0, 255)),
        (axes[0, 2], signed_to_uint8(gy),
         "手动 Gy（y 方向梯度，突出水平边缘）", "gray", (0, 255)),
        (axes[1, 0], to_uint8(magnitude), "手动梯度幅值", "gray", (0, 255)),
        (axes[1, 1], to_uint8(cv_mag), "cv2.Sobel 幅值（同边界条件对照）", "gray", (0, 255)),
    ]

    for ax, data, title, cmap, (vmin, vmax) in panels:
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")

    # 梯度方向用循环色表显示，0° 与 180° 等价（同一条无向边缘）。
    angle_im = axes[1, 2].imshow(angle, cmap="hsv", vmin=0, vmax=180)
    axes[1, 2].set_title("手动梯度方向（0~180°，无向）")
    axes[1, 2].axis("off")
    colorbar = fig.colorbar(
        angle_im, ax=axes[1, 2], fraction=0.046, pad=0.04,
        ticks=[0, 45, 90, 135, 180],
    )
    colorbar.set_label("梯度方向 / °")

    fig.suptitle("任务 1：手写 Sobel 梯度算子", fontsize=15)
    fig.text(
        0.5, 0.012,
        f"手动 Sobel 与 cv2.Sobel 的最大绝对误差：{diff_mag:.6g}"
        "（两者均使用 BORDER_REFLECT_101）",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=1.8)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "task1_sobel.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
