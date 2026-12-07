# 第三题：手动实现 Harris 角点检测
# python src/task3_harris.py [--image 图片路径]

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (convolve2d, gaussian_kernel, setup_plot,
                    sobel_gradient)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def harris_response(gray, k=0.05, window_size=5, sigma=1.0):
    # 响应 R = det(M) - k*(trace(M))^2
    # M 的三个元素是 Ix^2、Iy^2、Ix*Iy 经高斯窗口加权求和
    gray = np.asarray(gray, dtype=np.float64)

    ix, iy, _, _ = sobel_gradient(gray)

    ixx = ix * ix
    iyy = iy * iy
    ixy = ix * iy

    window = gaussian_kernel(window_size, sigma)
    A = convolve2d(ixx, window)
    B = convolve2d(ixy, window)
    C = convolve2d(iyy, window)

    R = (A * C - B ** 2) - k * (A + C) ** 2
    return R


def find_corners(R, ratio=0.1, neighborhood=5):
    # 阈值 0.1*max(R)，再做 5x5 邻域非极大抑制去重
    h, w = R.shape
    threshold = ratio * R.max()
    if threshold <= 0:
        return [], threshold

    pad = neighborhood // 2
    padded = np.pad(R, pad, mode="constant", constant_values=-np.inf)
    corners = []
    for i in range(pad, h + pad):
        for j in range(pad, w + pad):
            value = R[i - pad, j - pad]
            if value > threshold:
                local = padded[i - pad:i + pad + 1, j - pad:j + pad + 1]
                if value >= local.max():
                    corners.append((j - pad, i - pad))
    return corners, threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(args.image)

    R = harris_response(gray)
    corners, threshold = find_corners(R)

    marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for x, y in corners:
        cv2.circle(marked, (x, y), 5, (255, 0, 0), 1)

    # 拿 opencv 的 goodFeaturesToTrack 对照
    cv_corners = cv2.goodFeaturesToTrack(gray, maxCorners=200,
                                         qualityLevel=0.1, minDistance=8)
    cv_marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if cv_corners is not None:
        for (x, y) in cv_corners[:, 0, :]:
            cv2.circle(cv_marked, (int(x), int(y)), 5, (255, 0, 0), 1)

    print(f"R 阈值 = {threshold:.1f}, 手动检测角点 = {len(corners)} 个")
    print(f"cv2.goodFeaturesToTrack 检测角点 = "
          f"{0 if cv_corners is None else len(cv_corners)} 个")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("原图")

    # R 值域大，正值压到 0~1 再显示
    response_vis = np.clip(np.maximum(R, 0) / (0.1 * R.max()), 0, 1)
    axes[0, 1].imshow(response_vis, cmap="hot")
    axes[0, 1].set_title("Harris 响应 R (亮=角点倾向)")

    axes[1, 0].imshow(marked)
    axes[1, 0].set_title(f"手动 Harris：{len(corners)} 个角点")

    axes[1, 1].imshow(cv_marked)
    axes[1, 1].set_title("cv2.goodFeaturesToTrack 对照")

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("任务 3：手动实现 Harris 角点检测", fontsize=14)
    fig.tight_layout()

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "task3_harris.png"
    fig.savefig(out, bbox_inches="tight")
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
