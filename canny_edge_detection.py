from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


IMAGE_PATH = Path(__file__).resolve().parent.parent / "test4.jpg"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "output" / "test4_canny.png"

SIGMA = 1.4
KERNEL_SIZE = 5
LOW_THRESHOLD = 40.0
HIGH_THRESHOLD = 100.0


def gradient_magnitude_direction(
    blurred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gradient_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gradient_x, gradient_y)
    # 方向与边缘走向垂直，对 180° 取模即可只保留 4 个方向。
    direction = cv2.phase(gradient_x, gradient_y, angleInDegrees=True) % 180.0
    return magnitude, direction


def non_maximum_suppression(
    magnitude: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    padded = np.pad(magnitude, 1, mode="edge")

    # 梯度角度量化为 0°、45°、90°、135° 四个方向。
    index = np.rint(direction / 45.0).astype(np.int32) % 4

    left, right = padded[1:-1, :-2], padded[1:-1, 2:]
    up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
    up_left, down_right = padded[:-2, :-2], padded[2:, 2:]
    up_right, down_left = padded[:-2, 2:], padded[2:, :-2]

    # 0° -> 左右；45° -> 左上/右下；90° -> 上下；135° -> 右上/左下。
    neighbor_one = np.choose(index, [right, down_right, down, down_left])
    neighbor_two = np.choose(index, [left, up_left, up, up_right])

    keep = (magnitude >= neighbor_one) & (magnitude >= neighbor_two)
    return np.where(keep, magnitude, 0.0)


def hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    edges = strong.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)

    # 反复膨胀一步，把与当前边缘 8 邻接的弱像素并入，直到不再增长。
    while True:
        grown = cv2.dilate(edges.astype(np.uint8), kernel) > 0
        new_pixels = grown & weak & ~edges
        if not new_pixels.any():
            return edges
        edges |= new_pixels


def save_panels(
    panels: list[tuple[np.ndarray, str, float | None]],
    columns: int,
    title: str,
    path: Path,
    figsize: tuple[float, float],
) -> None:
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=figsize, squeeze=False)

    for axis, (panel, panel_title, gray_max) in zip(axes.ravel(), panels):
        if gray_max is None:
            axis.imshow(panel)
        else:
            axis.imshow(panel, cmap="gray", vmin=0, vmax=gray_max)
        axis.set_title(panel_title, fontsize=11)
        axis.axis("off")

    figure.suptitle(title, fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {IMAGE_PATH}")

    # 步骤 1：高斯滤波。
    blurred = cv2.GaussianBlur(
        image,
        (KERNEL_SIZE, KERNEL_SIZE),
        SIGMA,
    )

    # 步骤 2：一阶差分求梯度幅值与方向。
    magnitude, direction = gradient_magnitude_direction(blurred)

    # 步骤 3：沿梯度方向做非极大值抑制。
    thinned = non_maximum_suppression(magnitude, direction)

    # 步骤 4：双阈值检测与滞后连接。
    strong = thinned >= HIGH_THRESHOLD
    weak = (thinned >= LOW_THRESHOLD) & ~strong
    edges = hysteresis(strong, weak)


    # 双阈值结果：白色为强边缘，橙色为弱边缘。
    threshold_rgb = np.zeros((*image.shape, 3), dtype=np.uint8)
    threshold_rgb[weak] = (255, 170, 80)
    threshold_rgb[strong] = (255, 255, 255)

    # 最终边缘：黑色背景 + 白色边缘。
    edge_rgb = np.zeros((*image.shape, 3), dtype=np.uint8)
    edge_rgb[edges] = (255, 255, 255)

    maximum = float(magnitude.max())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    save_panels(
        [
            (image, "Original (grayscale)", 255),
            (
                blurred,
                f"Gaussian blur ({KERNEL_SIZE}×{KERNEL_SIZE}, σ={SIGMA})",
                255,
            ),
            (magnitude, "Gradient magnitude |∇I|", maximum),
            (thinned, "Non-maximum suppression (NMS)", maximum),
            (
                threshold_rgb,
                f"Double threshold (low={LOW_THRESHOLD:g}, high={HIGH_THRESHOLD:g})",
                None,
            ),
            (edge_rgb, "Edge linking (final edges)", None),
        ],
        columns=3,
        title="Canny Edge Detection Pipeline (gradient / NMS / edge linking)",
        path=OUTPUT_PATH,
        figsize=(14, 9),
    )



if __name__ == "__main__":
    main()
