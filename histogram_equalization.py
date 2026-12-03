from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def manual_histogram_equalization(image: np.ndarray) -> np.ndarray:
    # 统计各灰度级像素数，并计算累积分布函数。
    histogram = np.bincount(image.ravel(), minlength=256)
    cdf = histogram.cumsum()
    occupied_bins = np.flatnonzero(histogram)

    # 空图或只有单一灰度值时无需进行映射。
    if occupied_bins.size == 0:
        return image.copy()

    # 按累计分布构造灰度映射表，将有效范围拉伸至 0–255。
    cdf_min = cdf[occupied_bins[0]]
    denominator = image.size - cdf_min
    if denominator == 0:
        return image.copy()

    lookup_table = np.rint((cdf - cdf_min) * (255.0 / denominator))
    lookup_table = np.clip(lookup_table, 0, 255).astype(np.uint8)
    return lookup_table[image]


def main() -> None:
    # 读取同目录下的示例图像，并转换为灰度图。
    image_path = Path(__file__).with_name("test_6.jpg")
    original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # 分别运行手动实现和 OpenCV 函数，统计两者的像素差异。
    manual_result = manual_histogram_equalization(original)
    opencv_result = cv2.equalizeHist(original)

    # 第一行展示图像；第二行展示原图、均衡化结果和差异直方图。
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    images = (
        (original, "Original grayscale image"),
        (manual_result, "Manual equalization"),
        (opencv_result, "OpenCV equalization"),
    )
    for axis, (image, title) in zip(axes[0], images):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")

    # 比较均衡化前后的灰度分布，并叠加手动实现与 OpenCV 的结果。
    axes[1, 0].hist(original.ravel(), bins=256, range=(0, 256), color="gray")
    axes[1, 0].set_title("Original histogram")
    axes[1, 1].hist(
        manual_result.ravel(),
        bins=256,
        range=(0, 256),
        color="tab:blue",
        alpha=0.6,
        label="Manual",
    )
    axes[1, 1].hist(
        opencv_result.ravel(),
        bins=256,
        range=(0, 256),
        color="tab:orange",
        alpha=0.6,
        label="OpenCV",
    )
    axes[1, 1].set_title("Equalized histograms")
    axes[1, 1].legend()

    # 显示两种实现逐像素绝对差异及各图的坐标范围。
    difference = np.abs(manual_result.astype(np.int16) - opencv_result.astype(np.int16))
    axes[1, 2].hist(difference.ravel(), bins=np.arange(-0.5, 256.5, 1), color="tab:red")
    axes[1, 2].set_title("Absolute difference histogram")
    axes[1, 2].set_xlabel("Pixel difference")

    for axis in axes[1]:
        axis.set_xlim(0, 255)
        axis.set_ylabel("Pixel count")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
