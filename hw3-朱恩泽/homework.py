import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def make_sample(path):
    """生成包含不同方向边缘、明显角点与暗部细节的固定测试图"""
    height, width = 360, 480
    background = np.tile(np.linspace(42, 92, width, dtype=np.float32), (height, 1))
    rng = np.random.default_rng(2026)
    background += rng.normal(0, 1.8, (height, width))
    image = np.clip(background, 0, 255).astype(np.uint8)
    cv2.rectangle(image, (45, 45), (175, 160), 177, -1)
    cv2.rectangle(image, (77, 75), (143, 130), 70, -1)
    cv2.circle(image, (305, 100), 57, 157, -1)
    polygon = np.array([[270, 235], [365, 201], [426, 295], [290, 315]])
    cv2.fillPoly(image, [polygon], 190)
    cv2.line(image, (30, 281), (215, 214), 150, 4)
    cv2.putText(image, 'CV 3', (45, 337), cv2.FONT_HERSHEY_SIMPLEX, 1, 175, 2)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'无法保存示例图片: {path}')
    return image


def sobel_gradient(image):
    """用 Sobel 一阶差分计算 x/y 梯度、幅值和方向。"""
    gradient_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, direction = cv2.cartToPolar(gradient_x, gradient_y, angleInDegrees=True)
    return gradient_x, gradient_y, magnitude, direction


def to_display(image):
    """只为显示做归一化，不改变算法计算用的原始数值。"""
    if image.max() == image.min():
        return np.zeros(image.shape, np.uint8)
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def non_maximum_suppression(magnitude, direction):
    """将方向量化为 0/45/90/135 度，与两侧邻点比较"""
    angle = direction % 180
    padded = np.pad(magnitude, 1, mode='constant')
    center = padded[1:-1, 1:-1]
    horizontal = (angle < 22.5) | (angle >= 157.5)
    diagonal_up = (angle >= 22.5) & (angle < 67.5)
    vertical = (angle >= 67.5) & (angle < 112.5)
    diagonal_down = (angle >= 112.5) & (angle < 157.5)
    keep = np.zeros(magnitude.shape, dtype=bool)
    keep |= horizontal & (center >= padded[1:-1, :-2]) & (center >= padded[1:-1, 2:])
    keep |= diagonal_up & (center >= padded[:-2, :-2]) & (center >= padded[2:, 2:])
    keep |= vertical & (center >= padded[:-2, 1:-1]) & (center >= padded[2:, 1:-1])
    keep |= diagonal_down & (center >= padded[2:, :-2]) & (center >= padded[:-2, 2:])
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    return np.where(keep, magnitude, 0)


def hysteresis(nms, low_threshold, high_threshold):
    """从强边缘出发，以八邻域广度优先搜索连接弱边缘"""
    if not 0 <= low_threshold <= high_threshold:
        raise ValueError('阈值需满足 0 <= 低阈值 <= 高阈值')
    strong = (nms >= high_threshold) & (nms > 0)
    weak = (nms >= low_threshold) & (nms > 0)
    linked = strong.copy()
    queue = deque(map(tuple, np.argwhere(strong)))
    height, width = nms.shape
    while queue:
        row, column = queue.popleft()
        for delta_row in (-1, 0, 1):
            for delta_column in (-1, 0, 1):
                neighbor_row, neighbor_column = row + delta_row, column + delta_column
                if (0 <= neighbor_row < height and 0 <= neighbor_column < width
                        and weak[neighbor_row, neighbor_column]
                        and not linked[neighbor_row, neighbor_column]):
                    linked[neighbor_row, neighbor_column] = True
                    queue.append((neighbor_row, neighbor_column))
    return (linked * 255).astype(np.uint8), (strong * 255).astype(np.uint8)


def manual_canny(image, low_threshold=35, high_threshold=80, sigma=1.2):
    """依次实现高斯去噪、Sobel、非极大值抑制及双阈值边缘连接"""
    blurred = cv2.GaussianBlur(image, (5, 5), sigmaX=sigma)
    _, _, magnitude, direction = sobel_gradient(blurred)
    suppressed = non_maximum_suppression(magnitude, direction)
    edges, strong = hysteresis(suppressed, low_threshold, high_threshold)
    return blurred, magnitude, direction, suppressed, strong, edges


def manual_harris(image, window_size=5, k=0.04, threshold_ratio=0.015):
    """用窗口尺寸控制结构张量高斯加权，再对 Harris 响应做阈值及 NMS"""
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError('窗口尺寸必须是 >= 3 的奇数')
    blurred = cv2.GaussianBlur(image, (3, 3), sigmaX=1)
    gradient_x, gradient_y, _, _ = sobel_gradient(blurred)
    gradient_x /= 8.0
    gradient_y /= 8.0
    gaussian = lambda values: cv2.GaussianBlur(values, (window_size, window_size), 0)
    tensor_xx = gaussian(gradient_x * gradient_x)
    tensor_yy = gaussian(gradient_y * gradient_y)
    tensor_xy = gaussian(gradient_x * gradient_y)
    determinant = tensor_xx * tensor_yy - tensor_xy * tensor_xy
    trace = tensor_xx + tensor_yy
    response = determinant - k * trace * trace
    local_maxima = cv2.dilate(response, np.ones((3, 3), np.uint8))
    corners = (response > 0) & (response >= threshold_ratio * response.max())
    corners &= response == local_maxima
    corners[[0, -1], :] = False
    corners[:, [0, -1]] = False
    return response, corners


def manual_equalize(image):
    """利用直方图累计分布函数构造查找表"""
    counts = np.bincount(image.ravel(), minlength=256)
    cumulative = counts.cumsum()
    nonzero = cumulative[counts > 0]
    if len(nonzero) <= 1:
        return image.copy()
    cumulative_min = nonzero[0]
    mapping = np.round((cumulative - cumulative_min) * 255 / (image.size - cumulative_min))
    mapping = np.clip(mapping, 0, 255).astype(np.uint8)
    return mapping[image]


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'无法保存图片: {path}')


def panel(images, labels, columns=3):
    """生成标有名称的多图对比板，缺位以黑色填充"""
    height, width = images[0].shape[:2]
    cells = []
    for image, label in zip(images, labels):
        color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        cell = np.full((height + 38, width, 3), 32, np.uint8)
        cell[38:, :] = color
        cv2.putText(cell, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % columns:
        cells.append(np.full_like(cells[0], 32))
    return cv2.vconcat([cv2.hconcat(cells[index:index + columns])
                        for index in range(0, len(cells), columns)])


def histogram_plot(before, after):
    """画出均衡化前后各灰度级的像素频数"""
    canvas = np.full((240, 512, 3), 25, np.uint8)
    for image, color in ((before, (255, 130, 80)), (after, (70, 220, 90))):
        counts = np.bincount(image.ravel(), minlength=256)
        scale = 195 / max(1, counts.max())
        points = np.array([(index * 2, 219 - int(count * scale))
                           for index, count in enumerate(counts)], np.int32)
        cv2.polylines(canvas, [points], False, color, 1)
    cv2.putText(canvas, 'Before', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 130, 80), 1)
    cv2.putText(canvas, 'After', (110, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (70, 220, 90), 1)
    return canvas


def run(image, output):
    output.mkdir(parents=True, exist_ok=True)
    gradient_x, gradient_y, magnitude, _ = sobel_gradient(image)
    save_image(output / '01_sobel.png', panel(
        [image, to_display(np.abs(gradient_x)), to_display(np.abs(gradient_y)), to_display(magnitude)],
        ['Original', 'Sobel |Gx|', 'Sobel |Gy|', 'Gradient magnitude']))

    blurred, canny_magnitude, direction, nms, strong, edges = manual_canny(image)
    save_image(output / '02_canny.png', panel(
        [image, blurred, to_display(canny_magnitude),
         to_display(np.where(canny_magnitude >= 35, direction, 0)),
         to_display(nms), strong, edges],
        ['Original', 'Gaussian blur', 'Gradient magnitude',
         'Gradient direction', 'NMS', 'Strong edges', 'Linked edges']))

    response, corners = manual_harris(image)
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for row, column in np.argwhere(corners):
        cv2.circle(overlay, (int(column), int(row)), 3, (0, 0, 255), 1)
    save_image(output / '03_harris.png', panel(
        [image, to_display(np.maximum(response, 0)), overlay],
        ['Original', 'Positive Harris response', f'Corners (window=5, n={corners.sum()})']))

    comparisons = []
    for window_size in (3, 5, 9):
        _, positions = manual_harris(image, window_size=window_size)
        marked = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for row, column in np.argwhere(positions):
            cv2.circle(marked, (int(column), int(row)), 3, (0, 0, 255), 1)
        comparisons.append(marked)
        print(f'Harris 窗口 {window_size}x{window_size}：{positions.sum()} 个角点')
    save_image(output / '04_harris_windows.png', panel(
        comparisons, ['Window 3x3', 'Window 5x5', 'Window 9x9']))

    equalized = manual_equalize(image)
    save_image(output / '05_equalization.png', panel(
        [image, equalized], ['Original', 'Manual equalization'], columns=2))
    save_image(output / '06_histograms.png', histogram_plot(image, equalized))
    print(f'直方图均衡化前后灰度范围：{image.min()}–{image.max()} / '
          f'{equalized.min()}–{equalized.max()}')
    print(f'结果保存在：{output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='自定义输入图像；默认生成并使用示例图')
    parser.add_argument('--output', type=Path, default=ROOT / 'results', help='结果目录')
    args = parser.parse_args()
    if args.input:
        image = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
        if image is None:
            parser.error(f'无法读取输入图像：{args.input}')
    else:
        sample_path = ROOT / 'sample.png'
        image = make_sample(sample_path)
    run(image, args.output)


if __name__ == '__main__':
    main()
