# 第二题：手动实现 Canny 边缘检测
# python src/task2_canny.py [--image 图片路径]

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (convolve2d, gaussian_kernel, setup_plot,
                    sobel_gradient, to_uint8)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

STRONG = 255
WEAK = 75


def non_max_suppression(magnitude, angle):
    # 非极大抑制：只保留沿梯度方向上的局部最大值
    # 方向先归到 0/45/90/135 四类，再跟轴线上的两个邻居比
    h, w = magnitude.shape
    out = np.zeros_like(magnitude)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            a = angle[i, j]
            if a < 22.5 or a >= 157.5:          # 水平
                q, r = magnitude[i, j - 1], magnitude[i, j + 1]
            elif a < 67.5:                       # 45 度
                q, r = magnitude[i - 1, j + 1], magnitude[i + 1, j - 1]
            elif a < 112.5:                      # 垂直
                q, r = magnitude[i - 1, j], magnitude[i + 1, j]
            else:                                # 135 度
                q, r = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]
            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                out[i, j] = magnitude[i, j]
    return out


def double_threshold(nms, low, high):
    # 分成三档：强边缘、弱边缘、不要的
    out = np.zeros_like(nms, dtype=np.uint8)
    out[nms >= high] = STRONG
    out[(nms >= low) & (nms < high)] = WEAK
    return out


def hysteresis(img):
    # 边缘连接：反复扫，弱边缘只要挨着强边缘就变成强边缘
    # 扫到没有变化为止，剩下孤立的弱边缘全删掉
    changed = True
    while changed:
        changed = False
        strong_map = img == STRONG
        weak_positions = np.argwhere(img == WEAK)
        for i, j in weak_positions:
            if strong_map[i - 1:i + 2, j - 1:j + 2].any():
                img[i, j] = STRONG
                changed = True
    img[img == WEAK] = 0
    return img


def canny_manual(gray, sigma=1.0, low_ratio=0.4, high_ratio=0.2):
    # 五步：滤波 -> 梯度 -> NMS -> 双阈值 -> 连接
    # 阈值按最大梯度的比例取
    smoothed = convolve2d(gray, gaussian_kernel(5, sigma))

    _, _, magnitude, angle = sobel_gradient(smoothed)

    nms = non_max_suppression(magnitude, angle)

    high = high_ratio * magnitude.max()
    low = low_ratio * high
    thresholded = double_threshold(nms, low, high)

    edges = hysteresis(thresholded.copy())
    return smoothed, magnitude, nms, thresholded, edges, low, high


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(args.image)

    smoothed, magnitude, nms, thresholded, edges, low, high = canny_manual(gray)

    # opencv 对照，阈值固定 50/150
    cv_edges = cv2.Canny(gray, 50, 150)

    panels = [
        ("原图", gray, "gray"),
        ("1 高斯滤波后", to_uint8(smoothed), "gray"),
        ("2 梯度幅值", to_uint8(magnitude), "gray"),
        ("3 非极大抑制后", to_uint8(nms), "gray"),
        ("4 双阈值 (白=强 灰=弱)", thresholded, "gray"),
        ("5 手动 Canny 最终结果", edges, "gray"),
        ("cv2.Canny 对照", cv_edges, "gray"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (title, data, cmap) in zip(axes.flat, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    # 右下角留个位置写参数
    info = axes.flat[-1]
    info.axis("off")
    info.text(0.02, 0.95,
              f"自适应阈值\nlow  = {low:.1f}\nhigh = {high:.1f}\n\n"
              f"手动检测边缘像素: {(edges > 0).sum()}\n"
              f"cv2 检测边缘像素: {(cv_edges > 0).sum()}",
              transform=info.transAxes, va="top", fontsize=11)

    fig.suptitle("任务 2：手动实现 Canny 边缘检测", fontsize=14)
    fig.tight_layout()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "task2_canny.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"阈值 low={low:.1f}, high={high:.1f}")
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
