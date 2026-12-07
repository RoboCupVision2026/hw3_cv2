"""
四个图像处理算法的手动实现：
1. Sobel 梯度算子
2. Canny 边缘检测（包含高斯平滑、梯度、非极大值抑制、双阈值和滞后连接）
3. Harris 角点检测（包含梯度、结构张量、响应值和局部极大值筛选）
4. 灰度直方图均衡化（手动计算直方图、累积分布和映射表）

说明：允许使用 OpenCV 读取/保存/显示图像及进行基础滤波；
核心算法步骤均在本文件中显式实现。
"""
import cv2
import numpy as np


def to_gray(image):
    """将输入图像转换为 uint8 灰度图。"""
    if image is None:
        raise ValueError("输入图像为空，请检查图片路径。")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("不支持的图像维度。")
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def sobel_filter(image):
    """
    Sobel 梯度算子。
    用两个 3×3 Sobel 卷积核分别计算 x、y 方向梯度，
    再计算梯度幅值。这里使用 cv2.filter2D 完成卷积。
    """
    gray = to_gray(image).astype(np.float32)
    kernel_x = np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1, -2, -1],
                         [ 0,  0,  0],
                         [ 1,  2,  1]], dtype=np.float32)

    gx = cv2.filter2D(gray, cv2.CV_32F, kernel_x)
    gy = cv2.filter2D(gray, cv2.CV_32F, kernel_y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # 将梯度幅值归一化到 0~255，便于保存和显示
    result = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return result.astype(np.uint8), gx, gy


def gaussian_kernel(size=5, sigma=1.4):
    """根据二维高斯函数手动生成高斯核，并归一化。"""
    if size < 3 or size % 2 == 0:
        raise ValueError("高斯核尺寸必须是大于等于 3 的奇数。")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0。")

    radius = size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def non_maximum_suppression(magnitude, angle):
    """
    Canny 的非极大值抑制。
    将梯度方向量化为 0°、45°、90°、135°，
    只保留沿梯度方向局部最大的像素。
    """
    h, w = magnitude.shape
    output = np.zeros((h, w), dtype=np.float32)
    angle = angle % 180

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            direction = angle[y, x]
            current = magnitude[y, x]

            if (direction < 22.5) or (direction >= 157.5):
                before, after = magnitude[y, x - 1], magnitude[y, x + 1]
            elif direction < 67.5:
                before, after = magnitude[y - 1, x + 1], magnitude[y + 1, x - 1]
            elif direction < 112.5:
                before, after = magnitude[y - 1, x], magnitude[y + 1, x]
            else:
                before, after = magnitude[y - 1, x - 1], magnitude[y + 1, x + 1]

            if current >= before and current >= after:
                output[y, x] = current
    return output


def double_threshold(image, low_ratio=0.1, high_ratio=0.2):
    """
    双阈值分类：
    强边缘 = 大于高阈值；弱边缘 = 介于两个阈值之间；
    其余为非边缘。输出编码：强边缘 255，弱边缘 75。
    """
    if not (0 < low_ratio < high_ratio <= 1):
        raise ValueError("阈值比例需满足 0 < low_ratio < high_ratio <= 1。")

    maximum = float(image.max())
    if maximum == 0:
        return np.zeros(image.shape, dtype=np.uint8)

    high = maximum * high_ratio
    low = maximum * low_ratio
    result = np.zeros(image.shape, dtype=np.uint8)
    result[image >= high] = 255
    result[(image >= low) & (image < high)] = 75
    return result


def hysteresis_tracking(thresholded):
    """
    滞后边缘连接：弱边缘只要与某个强边缘连通（8 邻域），
    就保留为最终边缘；否则删除。
    """
    h, w = thresholded.shape
    result = np.zeros((h, w), dtype=np.uint8)
    strong_y, strong_x = np.where(thresholded == 255)
    stack = list(zip(strong_y.tolist(), strong_x.tolist()))

    # 从强边缘出发，递归式地扩展到相邻弱边缘
    for y, x in stack:
        result[y, x] = 255

    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if thresholded[ny, nx] == 75 and result[ny, nx] == 0:
                        result[ny, nx] = 255
                        stack.append((ny, nx))
    return result


def canny_manual(image, gaussian_size=5, sigma=1.4,
                 low_ratio=0.1, high_ratio=0.2):
    """
    手动实现 Canny 全流程。
    OpenCV 仅用于基础二维卷积，不调用 cv2.Canny。
    """
    gray = to_gray(image).astype(np.float32)

    # 1. 高斯平滑：减少噪声对梯度计算的影响
    kernel = gaussian_kernel(gaussian_size, sigma)
    smooth = cv2.filter2D(gray, cv2.CV_32F, kernel)

    # 2. Sobel 梯度和梯度方向
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)
    gx = cv2.filter2D(smooth, cv2.CV_32F, sx)
    gy = cv2.filter2D(smooth, cv2.CV_32F, sy)
    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx))

    # 3. 非极大值抑制
    thin = non_maximum_suppression(magnitude, angle)

    # 4. 双阈值
    thresholded = double_threshold(thin, low_ratio, high_ratio)

    # 5. 滞后连接
    edges = hysteresis_tracking(thresholded)
    return edges, thin, thresholded


def harris_manual(image, block_size=2, ksize=3, k=0.04,
                  response_threshold=0.01, nms_size=5):
    """
    手动实现 Harris 角点检测。
    计算 Ix、Iy，再对 Ix²、Iy²、IxIy 做局部求和，
    R = det(M) - k * trace(M)^2。最后进行阈值和局部极大值筛选。
    """
    gray = to_gray(image).astype(np.float32)

    # 1. 图像梯度
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)

    # 2. 结构张量 M 的三个分量
    ixx = cv2.boxFilter(gx * gx, cv2.CV_32F, (block_size, block_size))
    iyy = cv2.boxFilter(gy * gy, cv2.CV_32F, (block_size, block_size))
    ixy = cv2.boxFilter(gx * gy, cv2.CV_32F, (block_size, block_size))

    # 3. Harris 响应值
    determinant = ixx * iyy - ixy ** 2
    trace = ixx + iyy
    response = determinant - k * (trace ** 2)

    # 4. 相对阈值 + 局部极大值抑制，避免同一角点附近出现大量标记
    max_response = float(response.max())
    if max_response <= 0:
        return np.zeros(gray.shape, np.uint8), response, np.zeros(gray.shape, bool)

    candidate = response > (response_threshold * max_response)
    local_max = cv2.dilate(response, np.ones((nms_size, nms_size), np.uint8))
    corners = candidate & (response >= local_max)

    # 生成可视化图：在灰度图上用红色圆点标出角点
    visualization = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ys, xs = np.where(corners)
    for x, y in zip(xs, ys):
        cv2.circle(visualization, (int(x), int(y)), 3, (0, 0, 255), 1)
    return visualization, response, corners


def histogram_equalization_manual(image):
    """
    手动实现灰度直方图均衡化。
    先统计 0~255 灰度级频数，再计算归一化累积分布函数 CDF，
    最后建立查找表，将原灰度映射到均衡化灰度。
    """
    gray = to_gray(image)

    # 1. 统计直方图
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.int64)

    # 2. 累积分布函数
    cdf = hist.cumsum()
    nonzero = np.flatnonzero(hist)
    if len(nonzero) == 0:
        return gray.copy(), hist, hist.copy()

    # 减去第一个非零累计值，避免最小灰度被映射到非零值
    cdf_min = cdf[nonzero[0]]
    denominator = gray.size - cdf_min
    if denominator <= 0:
        return gray.copy(), hist, hist.copy()

    # 3. 建立 0~255 映射表
    mapping = np.round((cdf - cdf_min) / denominator * 255)
    mapping = np.clip(mapping, 0, 255).astype(np.uint8)

    # 4. 查表映射
    equalized = mapping[gray]
    equalized_hist = np.bincount(equalized.ravel(), minlength=256)
    return equalized, hist, equalized_hist
