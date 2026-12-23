"""任务 4：手写直方图均衡化。

课件中的离散公式：
    p(r_k) = n_k / N
    CDF(r_k) = sum_{i=0}^{k} p(r_i)
    s_k = round((L - 1) * CDF(r_k)),  L = 256
    输出图像 = LUT[输入图像]

说明：本实现默认严格按课件公式，不减 ``cdf_min``。OpenCV 的
``equalizeHist`` 会减去第一个非零灰度对应的 CDF 值做全范围拉伸，
因此在低对比度图上两者可能有几个灰度级的差异；用 ``--match-opencv``
可以切换到 OpenCV 口径进行核对。

用法：
    python src/task4_histeq.py
    python src/task4_histeq.py --image data/low_contrast.png --match-opencv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import setup_plot

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def histogram_equalization(
    gray: np.ndarray,
    subtract_cdf_min: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """手工做直方图均衡化。

    参数
    ----
    gray : 二维 uint8 灰度图
    subtract_cdf_min : 是否按 OpenCV 的做法减去最小 CDF 并重新拉伸

    返回
    ----
    equalized, hist, cdf, lut
        ``hist`` 是 256 维像素计数，``cdf`` 是归一化到 [0, 1] 的累积分布，
        ``lut`` 是 0~255 的查找表。
    """
    gray = np.asarray(gray)
    if gray.ndim != 2:
        raise ValueError("gray 必须是二维灰度图")
    if gray.size == 0:
        raise ValueError("gray 不能为空")
    if gray.dtype != np.uint8:
        gray = np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    # 1. 直方图与 PDF。
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)

    # 2. CDF。
    cdf_counts = np.cumsum(hist)
    cdf = cdf_counts / total

    # 3. 建立映射表。默认严格使用课件公式；可选减去 cdf_min 以对齐 OpenCV。
    if subtract_cdf_min:
        nonzero = np.flatnonzero(hist > 0)
        cdf_min = float(cdf_counts[nonzero[0]]) if nonzero.size else 0.0
        denominator = total - cdf_min
        if denominator <= 0:
            # 常量图没有可拉伸的动态范围。
            lut = np.zeros(256, dtype=np.uint8)
        else:
            scaled = (cdf_counts - cdf_min) / denominator * 255.0
            lut = np.clip(np.floor(scaled + 0.5), 0, 255).astype(np.uint8)
    else:
        # 四舍五入（half-up），对应课件中的“四舍五入”。
        lut = np.clip(np.floor(255.0 * cdf + 0.5), 0, 255).astype(np.uint8)

    # 4. 查找表替换：O(N) 完成整幅图的映射。
    equalized = lut[gray]
    return equalized, hist, cdf, lut


def main() -> None:
    parser = argparse.ArgumentParser(description="手写直方图均衡化")
    parser.add_argument("--image", default=str(ROOT / "data" / "xjtu_gate.png"))
    parser.add_argument(
        "--match-opencv",
        action="store_true",
        help="减去 cdf_min 重新拉伸，与 cv2.equalizeHist 的映射口径一致",
    )
    args = parser.parse_args()

    setup_plot()
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图片：{args.image}")

    equalized, hist_before, cdf, lut = histogram_equalization(
        gray, subtract_cdf_min=args.match_opencv
    )

    # OpenCV 对照
    cv_equalized = cv2.equalizeHist(gray)
    diff = int(
        np.abs(equalized.astype(np.int16) - cv_equalized.astype(np.int16)).max()
    )

    # 同时计算两种口径，便于说明“为什么低对比度图上可能差几个灰度级”。
    equalized_course = histogram_equalization(gray, subtract_cdf_min=False)[0]
    equalized_cv = histogram_equalization(gray, subtract_cdf_min=True)[0]
    diff_course = int(
        np.abs(equalized_course.astype(np.int16) - cv_equalized.astype(np.int16)).max()
    )
    diff_cv = int(
        np.abs(equalized_cv.astype(np.int16) - cv_equalized.astype(np.int16)).max()
    )

    hist_after = np.bincount(equalized.ravel(), minlength=256)
    manual_std = float(equalized.std())
    before_std = float(gray.std())

    print(
        f"口径: {'减 cdf_min（OpenCV 口径）' if args.match_opencv else '课件公式（不减 cdf_min）'}"
    )
    print(f"与 cv2.equalizeHist 最大像素差异: {diff}")
    print(f"课件公式口径差异: {diff_course}；OpenCV 口径差异: {diff_cv}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"原图（灰度 {gray.min()}~{gray.max()}）")

    axes[0, 1].imshow(equalized, cmap="gray", vmin=0, vmax=255)
    duration = "OpenCV 口径" if args.match_opencv else "课件公式"
    axes[0, 1].set_title(
        f"手动均衡后（{duration}，灰度 {equalized.min()}~{equalized.max()}）"
    )

    axes[0, 2].imshow(cv_equalized, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("cv2.equalizeHist 对照")

    # 灰度直方图对比
    levels = np.arange(256)
    axes[1, 0].step(levels, hist_before, where="mid", label="均衡前", linewidth=1.1)
    axes[1, 0].step(levels, hist_after, where="mid", label="均衡后",
                    linewidth=1.1, alpha=0.85)
    axes[1, 0].set_title("灰度直方图对比")
    axes[1, 0].set_xlabel("灰度级")
    axes[1, 0].set_ylabel("像素数")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # CDF 映射曲线（LUT 即 round(255*CDF)）
    axes[1, 1].plot(lut, label="映射曲线 T(r)", linewidth=1.4)
    axes[1, 1].plot([0, 255], [0, 255], "--", color="gray",
                    label="恒等映射", linewidth=1.0)
    axes[1, 1].set_title("CDF 映射曲线")
    axes[1, 1].set_xlabel("输入灰度 r")
    axes[1, 1].set_ylabel("输出灰度 s")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].set_ylim(0, 255)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    # 右下角写验证指标
    note = axes[1, 2]
    note.axis("off")
    note.text(
        0.0, 0.95,
        "验证结果\n"
        f"图像尺寸：{gray.shape[1]}×{gray.shape[0]}\n"
        f"与 cv2.equalizeHist 最大差异：{diff}\n"
        f"课件公式口径与 cv2 差异：{diff_course}\n"
        f"cdf_min 口径与 cv2 差异：{diff_cv}\n\n"
        f"灰度标准差：{before_std:.2f} → {manual_std:.2f}\n\n"
        "注：OpenCV 的 equalizeHist 会减去 cdf_min\n"
        "后重新拉伸；本实现默认严格按课件公式。",
        transform=note.transAxes,
        va="top", ha="left", fontsize=10,
        linespacing=1.55,
    )

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2]):
        ax.axis("off")

    fig.suptitle("任务 4：手写直方图均衡化", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.8)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "task4_histeq.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("结果已保存:", out)


if __name__ == "__main__":
    main()
