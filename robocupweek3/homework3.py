
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent


def read_image(path):
    """从文件字节解码，兼容 Windows 中文路径。"""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图像 {path}")
    return image


def save_image(path, image):    
    success, content = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"无法编码图像 {path}")
    path.write_bytes(content.tobytes())


def sobel(gray):
    """构造两个 Sobel 核，用 OpenCV 通用滤波函数计算梯度。"""
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    kernel_y = kernel_x.T.copy()

    # 使用浮点输出，保留梯度的负值和超过 255 的响应。
    gx = cv2.filter2D(gray, cv2.CV_32F, kernel_x, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(gray, cv2.CV_32F, kernel_y, borderType=cv2.BORDER_REFLECT_101)
    return gx, gy, np.hypot(gx, gy)


def non_maximum_suppression(magnitude, direction):
    """将角度分为四档，沿梯度方向只保留峰值。"""
    height, width = magnitude.shape
    thinned = np.zeros_like(magnitude)
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            angle = direction[y, x]
            center = magnitude[y, x]
            if angle < 22.5 or angle >= 157.5:
                first, second = magnitude[y, x - 1], magnitude[y, x + 1]
            elif angle < 67.5:
                first, second = magnitude[y - 1, x - 1], magnitude[y + 1, x + 1]
            elif angle < 112.5:
                first, second = magnitude[y - 1, x], magnitude[y + 1, x]
            else:
                first, second = magnitude[y - 1, x + 1], magnitude[y + 1, x - 1]
            if center > first and center >= second:
                thinned[y, x] = center
    return thinned

def hysteresis(thinned, low, high):
    
    strong = thinned >= high
    weak = (thinned >= low) & (thinned < high)
    edges = np.zeros(thinned.shape, dtype=np.uint8)
    edges[strong] = 255
    queue = deque(zip(*np.nonzero(strong)))
    height, width = thinned.shape

    while queue:
        y, x = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and weak[ny, nx] and edges[ny, nx] == 0:
                    # 入队时标记，确保一个弱像素只加入一次。
                    edges[ny, nx] = 255
                    queue.append((ny, nx))
    return edges


def canny(gray, low, high):
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), sigmaX=1.2)
    gx, gy, magnitude = sobel(blurred)
    direction = np.degrees(np.arctan2(gy, gx)) % 180
    thinned = non_maximum_suppression(magnitude, direction)
    return thinned, hysteresis(thinned, low, high)


def harris(color, gray, threshold_ratio, k=0.04):
    """计算 Harris 响应，在彩色原图上标出局部角点。"""
    gx, gy, _ = sobel(gray)
    # 对梯度乘积做高斯加权，构成每个像素的 2×2 二阶矩矩阵。
    xx = cv2.GaussianBlur(gx * gx, (5, 5), sigmaX=1)
    yy = cv2.GaussianBlur(gy * gy, (5, 5), sigmaX=1)
    xy = cv2.GaussianBlur(gx * gy, (5, 5), sigmaX=1)
    response = (xx * yy - xy**2) - k * (xx + yy)**2

    marked = color.copy()
    max_response = response.max()
    if max_response <= 0:
        return response, marked, 0

    # 膨胀给出各像素邻域的最大值，用于二维非极大值抑制。
    local_max = cv2.dilate(response, np.ones((7, 7), dtype=np.uint8))
    candidates = (response >= threshold_ratio * max_response) & (response == local_max)
    # 一个连通峰值区域只取一个位置，避免等高平台画出一簇圆。
    count, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
    pixels = np.flatnonzero(candidates)
    _, first = np.unique(labels.ravel()[pixels], return_index=True)
    for y, x in zip(*np.unravel_index(pixels[first], gray.shape)):
        cv2.circle(marked, (int(x), int(y)), 3, (0, 0, 230), 1, cv2.LINE_AA)
    return response, marked, count - 1


def equalize_histogram(gray):
    """用灰度计数、累计分布和查表完成均衡化。"""
    histogram = np.bincount(gray.ravel(), minlength=256)
    cdf = histogram.cumsum()
    cdf_min = cdf[histogram > 0][0]
    if cdf_min == gray.size:
        return gray.copy()

    mapping = np.rint(255 * (cdf - cdf_min) / (gray.size - cdf_min))
    return np.clip(mapping, 0, 255).astype(np.uint8)[gray]


def display_scale(values, peak=None):
    """将非负数值缩放到 0–255，只用于结果图。"""
    if peak is None:
        peak = values.max()
    if peak <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.rint(255 * values / peak).clip(0, 255).astype(np.uint8)


def histogram_comparison(before, after):
    """绘制均衡化前后的灰度直方图，两图使用同一纵轴尺度。"""
    histograms = [np.bincount(image.ravel(), minlength=256) for image in (before, after)]
    peak = max(histogram.max() for histogram in histograms)
    panels = []
    for histogram, title in zip(histograms, ("Before equalization", "After equalization")):
        panel = np.full((220, 310, 3), 255, dtype=np.uint8)
        cv2.putText(panel, title, (28, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.line(panel, (28, 37), (28, 192), (80, 80, 80), 1)
        cv2.line(panel, (28, 192), (285, 192), (80, 80, 80), 1)
        for level, count in enumerate(histogram):
            bar_height = round(150 * count / peak)
            if bar_height:
                cv2.line(panel, (29 + level, 191), (29 + level, 192 - bar_height), (166, 91, 39), 1)
        cv2.putText(panel, "0", (27, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(panel, "255", (262, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def overview(original, sobel_image, canny_image, harris_image, gray, equalized):
    """将主要结果排在同一张图里，方便对照。"""
    panels = []
    for title, image in (
        ("Original", original),
        ("Sobel magnitude", sobel_image),
        ("Canny edges", canny_image),
        ("Harris corners", harris_image),
        ("Grayscale", gray),
        ("Histogram equalization", equalized),
    ):
        color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        height, width = color.shape[:2]
        scale = min(360 / width, 290 / height)
        resized = cv2.resize(color, (max(1, round(width * scale)), max(1, round(height * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        panel = np.full((334, 376, 3), 255, dtype=np.uint8)
        h, w = resized.shape[:2]
        y, x = 38 + (290 - h) // 2, (376 - w) // 2
        panel[y:y + h, x:x + w] = resized
        cv2.putText(panel, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=PROJECT_DIR / "OIP.webp")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--low", type=float, default=40, help="Canny 低阈值")
    parser.add_argument("--high", type=float, default=100, help="Canny 高阈值")
    parser.add_argument("--harris-threshold", type=float, default=0.015, help="Harris 相对响应阈值")
    args = parser.parse_args()
    if not (0 < args.low < args.high < float("inf")):
        parser.error("Canny 阈值必须满足 0 < low < high，且都为有限值")
    if not (0 < args.harris_threshold <= 1):
        parser.error("Harris 相对阈值必须在 (0, 1] 内")

    color = read_image(args.image)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gx, gy, magnitude = sobel(gray)
    thinned, edges = canny(gray, args.low, args.high)
    response, corners, count = harris(color, gray, args.harris_threshold)
    equalized = equalize_histogram(gray)

    sobel_image = display_scale(magnitude)
    # 两个方向共用同一显示尺度，方便比较响应的强弱。
    derivative_peak = max(np.abs(gx).max(), np.abs(gy).max())
    results = {
        "01_gray.png": gray,
        "02_sobel_x.png": display_scale(np.abs(gx), derivative_peak),
        "03_sobel_y.png": display_scale(np.abs(gy), derivative_peak),
        "04_sobel_magnitude.png": sobel_image,
        "05_canny_thinned.png": display_scale(thinned),
        "06_canny_edges.png": edges,
        "07_harris_response.png": display_scale(np.maximum(response, 0)),
        "08_harris_corners.png": corners,
        "09_equalized.png": equalized,
        "10_histograms.png": histogram_comparison(gray, equalized),
        "overview.png": overview(color, sobel_image, edges, corners, gray, equalized),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, image in results.items():
        save_image(args.output / filename, image)
    print(f"检测到 {count} 个 Harris 角点，结果保存在 {args.output.resolve()}")


if __name__ == "__main__":
    main()
