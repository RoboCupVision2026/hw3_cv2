"""任务 2：手写 Canny 边缘检测。

流程：高斯滤波 → Sobel 梯度 → 非极大抑制（NMS）→ 双阈值 → 滞后连接。
所有核心步骤都在本文件中完成；``cv2.Canny`` 只用于最后的对照。

用法：
    python src/task2_canny.py
    python src/task2_canny.py --sigma 1.0 --high-ratio 0.2 --low-ratio 0.4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (
    convolve2d,
    gaussian_kernel,
    setup_plot,
    sobel_gradient,
    to_uint8,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

STRONG = 255
WEAK = 75


def non_max_suppression(magnitude: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """沿梯度方向做 3×3 非极大抑制。

    ``angle`` 是 Sobel 梯度的无向方向，定义在 [0, 180)：
      * 0°   ：梯度指向水平方向，比较左右邻居；
      * 45°  ：梯度指向右下/左上，比较 (i+1, j+1) 与 (i-1, j-1)；
      * 90°  ：梯度指向竖直方向，比较上下邻居；
      * 135° ：梯度指向右上/左下，比较 (i-1, j+1) 与 (i+1, j-1)。

    注意：图像坐标中 y 轴向下，因此 45°（Gx>0, Gy>0）是右下方向。
    这里的方向分支必须和 ``atan2(Gy, Gx)`` 的定义保持一致，否则会把
    45° 和 135° 的邻域取反，导致边缘被错误抑制。
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)
    if magnitude.shape != angle.shape:
        raise ValueError("magnitude 与 angle 的形状必须相同")

    h, w = magnitude.shape
    padded = np.pad(magnitude, 1, mode="constant", constant_values=0.0)
    out = np.zeros_like(magnitude, dtype=np.float64)

    for i in range(h):
        for j in range(w):
            center = padded[i + 1, j + 1]
            a = angle[i, j]
            if a < 22.5 or a >= 157.5:
                q = padded[i + 1, j]       # 左
                r = padded[i + 1, j + 2]   # 右
            elif a < 67.5:
                q = padded[i + 2, j + 2]   # 右下
                r = padded[i, j]           # 左上
            elif a < 112.5:
                q = padded[i, j + 1]       # 上
                r = padded[i + 2, j + 1]   # 下
            else:
                q = padded[i, j + 2]       # 右上
                r = padded[i + 2, j]       # 左下

            # 只保留沿梯度方向的局部极大值；边界像素也参与判断。
            if center >= q and center >= r:
                out[i, j] = center

    return out


def double_threshold(nms: np.ndarray, low: float, high: float) -> np.ndarray:
    """双阈值分类：强边缘=255，弱边缘=75，其他=0。"""
    if high <= 0:
        raise ValueError("高阈值必须大于 0，否则会把整幅图判成强边缘")
    if low < 0 or low > high:
        raise ValueError("低阈值必须满足 0 <= low <= high")

    nms = np.asarray(nms, dtype=np.float64)
    out = np.zeros_like(nms, dtype=np.uint8)
    out[nms >= high] = STRONG
    out[(nms >= low) & (nms < high)] = WEAK
    return out


def hysteresis(img: np.ndarray) -> np.ndarray:
    """滞后阈值连接：弱边缘与强边缘 8 邻域连通时才保留。

    使用补边后的强边缘图，避免 i=0 或 j=0 时切片出现负索引回绕。
    逐轮传播，直到没有新的弱边缘变成强边缘；最后删除剩余孤立弱边缘。
    """
    out = np.asarray(img, dtype=np.uint8).copy()
    if not np.any(out == WEAK):
        return out

    changed = True
    while changed:
        changed = False
        strong_padded = np.pad(
            out == STRONG, 1, mode="constant", constant_values=False
        )
        weak_positions = np.argwhere(out == WEAK)
        for i, j in weak_positions:
            # 补边后，(i, j) 的 3×3 邻域从 [i, i+3) 开始。
            if strong_padded[i:i + 3, j:j + 3].any():
                out[i, j] = STRONG
                changed = True

    out[out == WEAK] = 0
    return out


def canny_manual(
    gray: np.ndarray,
    sigma: float = 1.0,
    low_ratio: float = 0.4,
    high_ratio: float = 0.2,
    gaussian_size: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """手写 Canny，返回每一步的中间结果。

    ``high = high_ratio * max(magnitude)``，``low = low_ratio * high``。
    这样比值不依赖图像尺寸和灰度范围，默认 high/low 约为 2.5。
    """
    if gaussian_size <= 0 or gaussian_size % 2 == 0:
        raise ValueError("gaussian_size 必须是正奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")
    if not (0.0 < low_ratio < 1.0):
        raise ValueError("low_ratio 是 low/high 的比值，必须在 (0, 1) 内")
    if not (0.0 < high_ratio <= 1.0):
        raise ValueError("high_ratio 必须在 (0, 1] 内")

    gray = np.asarray(gray, dtype=np.float64)

    # 1. 高斯滤波：先平滑噪声，再做差分，避免噪声被导数放大。
    smoothed = convolve2d(gray, gaussian_kernel(gaussian_size, sigma))

    # 2. Sobel 求梯度幅值和方向。
    _, _, magnitude, angle = sobel_gradient(smoothed)

    # 3. 沿梯度方向做非极大抑制，把粗边缘细化成单像素。
    nms = non_max_suppression(magnitude, angle)

    # 4. 按最大梯度自适应取高/低阈值，并分类。
    max_magnitude = float(magnitude.max())
    if max_magnitude <= 0.0:
        zeros = np.zeros_like(magnitude, dtype=np.float64)
        thresholded = np.zeros_like(gray, dtype=np.uint8)
        return smoothed, zeros, zeros, thresholded, thresholded.copy(), 0.0, 0.0

    high = high_ratio * max_magnitude
    low = low_ratio * high
    thresholded = double_threshold(nms, low, high)

    # 5. 滞后连接：只保留和强边缘连通的弱边缘。
    edges = hysteresis(thresholded)
    return smoothed, magnitude, nms, thresholded, edges, low, high


def main() -> None:
    parser = argparse.ArgumentParser(description="手写 Canny 边缘检测")
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    parser.add_argument("--sigma", type=float, default=1.0, help="高斯标准差")
    parser.add_argument("--gaussian-size", type=int, default=5, help="高斯核尺寸（奇数）")
    parser.add_argument("--high-ratio", type=float, default=0.2,
                        help="高阈值 = high_ratio * 最大梯度幅值")
    parser.add_argument("--low-ratio", type=float, default=0.4,
                        help="低阈值 = low_ratio * 高阈值")
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{args.image}")

    smoothed, magnitude, nms, thresholded, edges, low, high = canny_manual(
        gray,
        sigma=args.sigma,
        low_ratio=args.low_ratio,
        high_ratio=args.high_ratio,
        gaussian_size=args.gaussian_size,
    )

    # 对照实验：将同一张高斯平滑图、同一组阈值交给 cv2.Canny，
    # 并打开 L2gradient 以和手写的 hypot 幅值保持一致。
    smoothed_u8 = np.clip(np.rint(smoothed), 0, 255).astype(np.uint8)
    if high > 0:
        cv_edges = cv2.Canny(
            smoothed_u8, low, high, L2gradient=True
        )
    else:
        cv_edges = np.zeros_like(gray)

    manual_pixels = int(np.count_nonzero(edges))
    cv_pixels = int(np.count_nonzero(cv_edges))
    print(f"阈值 low={low:.2f}, high={high:.2f}")
    print(f"手动 Canny 边缘像素: {manual_pixels}")
    print(f"cv2.Canny 边缘像素: {cv_pixels}")

    panels = [
        ("原图", gray, "gray"),
        (f"1 高斯滤波后（{args.gaussian_size}×{args.gaussian_size}, σ={args.sigma:g}）",
         to_uint8(smoothed), "gray"),
        ("2 梯度幅值", to_uint8(magnitude), "gray"),
        ("3 非极大抑制后", to_uint8(nms), "gray"),
        ("4 双阈值（白=强，灰=弱）", thresholded, "gray"),
        ("5 手动 Canny 最终结果", edges, "gray"),
        ("cv2.Canny 对照（同一平滑图、同阈值）", cv_edges, "gray"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2))
    for ax, (title, data, cmap) in zip(axes.flat, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    # 右下角写参数和对照说明。
    info = axes.flat[-1]
    info.axis("off")
    info.text(
        0.0, 0.98,
        "参数与对照\n"
        f"high = {high:.1f}\n"
        f"low  = {low:.1f}\n"
        f"手动边缘像素：{manual_pixels}\n"
        f"cv2 边缘像素：{cv_pixels}\n\n"
        "NMS 方向量化：0°/45°/90°/135°\n"
        "45° 比较右下—左上；135° 比较右上—左下\n\n"
        "cv2 对照使用同一张高斯平滑图、同一组\n"
        "阈值，并设置 L2gradient=True。",
        transform=info.transAxes,
        va="top", ha="left", fontsize=10,
        linespacing=1.55,
    )

    fig.suptitle("任务 2：手写 Canny 边缘检测", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.8)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "task2_canny.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
