"""任务 3：手写 Harris 角点检测。

响应函数：
    M = [[A, B], [B, C]]
    A = G * (Ix^2), B = G * (Ix*Iy), C = G * (Iy^2)
    R = det(M) - k * trace(M)^2 = (A*C - B^2) - k*(A + C)^2

其中 Ix、Iy 由手写 Sobel 得到，G 为高斯窗口。核心代码不调用
``cv2.cornerHarris``；该函数只在最后用于同算法对照。

用法：
    python src/task3_harris.py
    python src/task3_harris.py --k 0.05 --ratio 0.1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import convolve2d, gaussian_kernel, setup_plot, sobel_gradient

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def harris_response(
    gray: np.ndarray,
    k: float = 0.05,
    window_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """计算 Harris 响应图 R（浮点数组，未归一化）。"""
    gray = np.asarray(gray, dtype=np.float64)
    if gray.ndim != 2:
        raise ValueError("gray 必须是二维灰度图")
    if not (0.0 < k < 0.25):
        raise ValueError("k 通常取 0.04~0.06")
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size 必须是正奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")

    # 1. 一阶导数：使用共同的手写 Sobel。
    ix, iy, _, _ = sobel_gradient(gray)

    # 2. 结构张量的三个元素，经高斯窗口加权求和。
    ixx = ix * ix
    iyy = iy * iy
    ixy = ix * iy
    window = gaussian_kernel(window_size, sigma)
    A = convolve2d(ixx, window)
    B = convolve2d(ixy, window)
    C = convolve2d(iyy, window)

    # 3. Harris 响应：det(M) - k * trace(M)^2。
    return (A * C - B ** 2) - k * (A + C) ** 2


def find_corners(
    R: np.ndarray,
    ratio: float = 0.1,
    neighborhood: int = 5,
) -> tuple[list[tuple[int, int]], float]:
    """在响应图上取正阈值，再做邻域非极大抑制。

    返回 ``(corners, threshold)``，其中角点坐标为 ``(x, y)``。
    阈值取 ``ratio * max(R)``；默认 0.1，即只保留最大响应的 10% 以上。
    """
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError("R 必须是二维数组")
    if neighborhood <= 0 or neighborhood % 2 == 0:
        raise ValueError("neighborhood 必须是正奇数")
    if ratio <= 0:
        raise ValueError("ratio 必须大于 0")

    max_response = float(R.max()) if R.size else 0.0
    if max_response <= 0:
        return [], 0.0
    threshold = ratio * max_response

    pad = neighborhood // 2
    padded = np.pad(R, pad, mode="constant", constant_values=-np.inf)
    corners: list[tuple[int, int]] = []

    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            value = R[i, j]
            if value <= threshold:
                continue

            local = padded[i:i + neighborhood, j:j + neighborhood]
            if value < local.max():
                continue

            # 若邻域内存在多个相等的最大值，只保留扫描顺序中的第一个，
            # 避免平坦高原上出现大量重复角点。
            equal_positions = np.argwhere(local == local.max())
            if len(equal_positions) > 1 and not np.array_equal(
                equal_positions[0], [pad, pad]
            ):
                continue

            corners.append((j, i))

    return corners, threshold


def draw_corners(
    gray: np.ndarray,
    corners: list[tuple[int, int]],
    color: tuple[int, int, int] = (255, 0, 0),
    radius: int = 5,
) -> np.ndarray:
    """在灰度图上用彩色圆圈标出角点。"""
    marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for x, y in corners:
        cv2.circle(marked, (int(x), int(y)), radius, color, 1, lineType=cv2.LINE_AA)
    return marked


def main() -> None:
    parser = argparse.ArgumentParser(description="手写 Harris 角点检测")
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    parser.add_argument("--k", type=float, default=0.05, help="Harris 响应系数")
    parser.add_argument("--window-size", type=int, default=5, help="高斯窗口尺寸")
    parser.add_argument("--sigma", type=float, default=1.0, help="高斯窗口标准差")
    parser.add_argument("--ratio", type=float, default=0.1,
                        help="角点阈值 = ratio * max(R)")
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{args.image}")

    # 1. 手写响应 + 手写非极大抑制。
    R = harris_response(
        gray, k=args.k, window_size=args.window_size, sigma=args.sigma
    )
    corners, threshold = find_corners(R, ratio=args.ratio, neighborhood=5)

    # 2. OpenCV 对照。cornerHarris 使用 box 窗口，参数保持一致，
    #    再用同一套 find_corners 做阈值处理和 5×5 非极大抑制。
    cv_R = cv2.cornerHarris(
        gray,
        blockSize=args.window_size,
        ksize=3,
        k=args.k,
        borderType=cv2.BORDER_REFLECT_101,
    )
    cv_corners, _ = find_corners(cv_R, ratio=args.ratio, neighborhood=5)

    marked = draw_corners(gray, corners)
    cv_marked = draw_corners(gray, cv_corners)

    print(f"R 阈值 = {threshold:.2f}")
    print(f"手动 Harris 角点: {len(corners)} 个")
    print(f"cv2.cornerHarris 角点: {len(cv_corners)} 个")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("原图")

    # 响应值动态范围很大。与角点阈值相同的上界做截断，
    # 让真正达到阈值的高响应区域发亮，背景保持较暗。
    plot_scale = threshold if threshold > 0 else (float(R.max()) or 1.0)
    response_vis = np.clip(R, 0.0, plot_scale) / plot_scale
    axes[0, 1].imshow(response_vis, cmap="hot", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title("Harris 响应 R（达到角点阈值部分高亮）")

    axes[1, 0].imshow(marked)
    axes[1, 0].set_title(f"手动 Harris：{len(corners)} 个角点")

    axes[1, 1].imshow(cv_marked)
    axes[1, 1].set_title(f"cv2.cornerHarris 对照：{len(cv_corners)} 个角点")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle("任务 3：手写 Harris 角点检测", fontsize=15)
    fig.text(
        0.5, 0.015,
        f"阈值 = {args.ratio:g}·max(R)，5×5 非极大抑制；手写窗口为高斯 "
        f"{args.window_size}×{args.window_size}（σ={args.sigma:g}），"
        "cv2.cornerHarris 使用同尺寸 box 窗口",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96), h_pad=2.2)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "task3_harris.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
