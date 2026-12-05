# 导入必要的库
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import seaborn as sns
from scipy import ndimage
from scipy.ndimage import gaussian_filter

# 设置matplotlib显示参数
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (15, 10)

# 设置seaborn样式
sns.set_style("whitegrid")

# 定义英文标题映射
TITLES = {
    'original': 'Original Image',
    'original_gray': 'Original Grayscale Image',
    'gaussian_blur': 'Gaussian Blur',
    'gradient_x': 'Gradient X (Gx)',
    'gradient_y': 'Gradient Y (Gy)',
    'gradient_magnitude': 'Gradient Magnitude',
    'gradient_direction': 'Gradient Direction',
    'non_max_suppression': 'Non-Maximum Suppression',
    'double_threshold': 'Double Threshold',
    'edge_tracking': 'Edge Tracking by Hysteresis',
    'canny_result': 'Canny Edge Detection Result',
    'canny_comparison': 'Canny Parameter Comparison',
    'sobel_x': 'Sobel X',
    'sobel_y': 'Sobel Y',
    'sobel_combined': 'Sobel Combined',
    'harris_response': 'Harris Response',
    'harris_corners': 'Harris Corners',
    'corner_comparison': 'Corner Detection Comparison',
    'structure_tensor': 'Structure Tensor',
    'eigenvalues': 'Eigenvalues Analysis',
    'corner_classification': 'Corner Classification'
}

print("Libraries imported successfully!")
# 读取和预处理图像
img = cv2.imread('lena.jpg')

if img is None:
    print("Error: Cannot read image file 'lena.jpg'. Please ensure the file exists in the current directory.")
else:
    print("Image loaded successfully!")

    # 转换为RGB和灰度图像
    img_rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    print(f"Original image shape: {img_rgb.shape}")
    print(f"Grayscale image shape: {img_gray.shape}")
    print(f"Pixel value range: {img_gray.min()} - {img_gray.max()}")

    # 显示原始图像
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(img_rgb)
    ax1.set_title(TITLES['original'], fontsize=14)
    ax1.axis('off')

    ax2.imshow(img_gray, cmap='gray')
    ax2.set_title(TITLES['original_gray'], fontsize=14)
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


# 手工实现Canny边缘检测的各个步骤
def manual_canny_edge_detection(image, sigma=1.0, low_threshold=50, high_threshold=150):
    """
    手工实现Canny边缘检测算法
    """
    print("=== Manual Canny Edge Detection Steps ===")

    # 步骤1: 高斯滤波降噪
    blurred = gaussian_filter(image.astype(np.float32), sigma=sigma)
    print(f"Step 1: Gaussian blur with σ={sigma} - completed")

    # 步骤2: 计算梯度
    # Sobel算子
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    # 卷积计算梯度
    grad_x = ndimage.convolve(blurred, sobel_x)
    grad_y = ndimage.convolve(blurred, sobel_y)

    # 梯度幅值和方向
    gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    gradient_direction = np.arctan2(grad_y, grad_x)

    print("Step 2: Gradient calculation - completed")

    # 步骤3: 非极大值抑制
    nms_result = non_maximum_suppression(gradient_magnitude, gradient_direction)
    print("Step 3: Non-maximum suppression - completed")

    # 步骤4: 双阈值检测
    strong_edges, weak_edges = double_threshold(nms_result, low_threshold, high_threshold)
    print(f"Step 4: Double threshold (low={low_threshold}, high={high_threshold}) - completed")

    # 步骤5: 边缘连接
    final_edges = edge_tracking_by_hysteresis(strong_edges, weak_edges)
    print("Step 5: Edge tracking by hysteresis - completed")

    return {
        'blurred': blurred,
        'grad_x': grad_x,
        'grad_y': grad_y,
        'gradient_magnitude': gradient_magnitude,
        'gradient_direction': gradient_direction,
        'nms_result': nms_result,
        'strong_edges': strong_edges,
        'weak_edges': weak_edges,
        'final_edges': final_edges
    }


def non_maximum_suppression(gradient_magnitude, gradient_direction):
    """非极大值抑制"""
    rows, cols = gradient_magnitude.shape
    suppressed = np.zeros_like(gradient_magnitude)

    # 将角度转换为0-180度
    angle = gradient_direction * 180.0 / np.pi
    angle[angle < 0] += 180

    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            try:
                q = 255
                r = 255

                # 角度0度
                if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                    q = gradient_magnitude[i, j + 1]
                    r = gradient_magnitude[i, j - 1]
                # 角度45度
                elif (22.5 <= angle[i, j] < 67.5):
                    q = gradient_magnitude[i + 1, j - 1]
                    r = gradient_magnitude[i - 1, j + 1]
                # 角度90度
                elif (67.5 <= angle[i, j] < 112.5):
                    q = gradient_magnitude[i + 1, j]
                    r = gradient_magnitude[i - 1, j]
                # 角度135度
                elif (112.5 <= angle[i, j] < 157.5):
                    q = gradient_magnitude[i - 1, j - 1]
                    r = gradient_magnitude[i + 1, j + 1]

                if (gradient_magnitude[i, j] >= q) and (gradient_magnitude[i, j] >= r):
                    suppressed[i, j] = gradient_magnitude[i, j]
                else:
                    suppressed[i, j] = 0

            except IndexError:
                pass

    return suppressed


def double_threshold(image, low_threshold, high_threshold):
    """双阈值检测"""
    strong_edges = np.zeros_like(image)
    weak_edges = np.zeros_like(image)

    strong_edges[image >= high_threshold] = 255
    weak_edges[(image >= low_threshold) & (image < high_threshold)] = 75

    return strong_edges, weak_edges


def edge_tracking_by_hysteresis(strong_edges, weak_edges):
    """边缘连接"""
    final_edges = strong_edges.copy()

    # 8-连通性检查
    for i in range(1, strong_edges.shape[0] - 1):
        for j in range(1, strong_edges.shape[1] - 1):
            if weak_edges[i, j] == 75:
                # 检查8邻域是否有强边缘
                if np.any(strong_edges[i - 1:i + 2, j - 1:j + 2] == 255):
                    final_edges[i, j] = 255

    return final_edges


# 执行手工实现
if img is not None:
    print("Starting manual Canny edge detection...")
    canny_steps = manual_canny_edge_detection(img_gray)
    print("Manual implementation completed!\\n")
if img is not None:
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))

    # 第一行：原始图像和预处理
    axes[0, 0].imshow(img_gray, cmap='gray')
    axes[0, 0].set_title(TITLES['original_gray'], fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(canny_steps['blurred'], cmap='gray')
    axes[0, 1].set_title(TITLES['gaussian_blur'], fontsize=14)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(canny_steps['gradient_magnitude'], cmap='gray')
    axes[0, 2].set_title(TITLES['gradient_magnitude'], fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：梯度分量
    axes[1, 0].imshow(canny_steps['grad_x'], cmap='gray')
    axes[1, 0].set_title(TITLES['gradient_x'], fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(canny_steps['grad_y'], cmap='gray')
    axes[1, 1].set_title(TITLES['gradient_y'], fontsize=14)
    axes[1, 1].axis('off')

    # 梯度方向可视化
    gradient_direction_deg = canny_steps['gradient_direction'] * 180 / np.pi
    axes[1, 2].imshow(gradient_direction_deg, cmap='hsv')
    axes[1, 2].set_title(TITLES['gradient_direction'], fontsize=14)
    axes[1, 2].axis('off')

    # 第三行：边缘检测步骤
    axes[2, 0].imshow(canny_steps['nms_result'], cmap='gray')
    axes[2, 0].set_title(TITLES['non_max_suppression'], fontsize=14)
    axes[2, 0].axis('off')

    # 双阈值结果（合并显示）
    double_threshold_result = canny_steps['strong_edges'] + canny_steps['weak_edges']
    axes[2, 1].imshow(double_threshold_result, cmap='gray')
    axes[2, 1].set_title(TITLES['double_threshold'], fontsize=14)
    axes[2, 1].axis('off')

    axes[2, 2].imshow(canny_steps['final_edges'], cmap='gray')
    axes[2, 2].set_title(TITLES['canny_result'], fontsize=14)
    axes[2, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 显示统计信息
    print("\\n=== Canny Edge Detection Statistics ===")
    print(f"Original image pixels: {img_gray.size}")
    print(f"Strong edge pixels: {np.sum(canny_steps['strong_edges'] == 255)}")
    print(f"Weak edge pixels: {np.sum(canny_steps['weak_edges'] == 75)}")
    print(f"Final edge pixels: {np.sum(canny_steps['final_edges'] == 255)}")
    print(f"Edge density: {np.sum(canny_steps['final_edges'] == 255) / img_gray.size * 100:.2f}%")
# OpenCV Canny实现对比和参数影响分析
if img is not None:
    # OpenCV实现
    opencv_canny = cv2.Canny(img_gray, 50, 150)

    # 不同参数的Canny结果
    canny_low = cv2.Canny(img_gray, 30, 100)  # 低阈值
    canny_high = cv2.Canny(img_gray, 100, 200)  # 高阈值
    canny_blur = cv2.Canny(cv2.GaussianBlur(img_gray, (5, 5), 1.5), 50, 150)  # 更强的模糊

    # 可视化对比
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 第一行：手工实现 vs OpenCV实现
    axes[0, 0].imshow(canny_steps['final_edges'], cmap='gray')
    axes[0, 0].set_title('Manual Implementation', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(opencv_canny, cmap='gray')
    axes[0, 1].set_title('OpenCV Implementation', fontsize=14)
    axes[0, 1].axis('off')

    # 差异图
    difference = np.abs(canny_steps['final_edges'].astype(int) - opencv_canny.astype(int))
    axes[0, 2].imshow(difference, cmap='hot')
    axes[0, 2].set_title('Difference Map', fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：参数影响
    axes[1, 0].imshow(canny_low, cmap='gray')
    axes[1, 0].set_title('Low Threshold (30, 100)', fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(canny_high, cmap='gray')
    axes[1, 1].set_title('High Threshold (100, 200)', fontsize=14)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(canny_blur, cmap='gray')
    axes[1, 2].set_title('With Stronger Blur', fontsize=14)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 定量比较
    print("\\n=== Canny Implementation Comparison ===")
    print(f"Manual implementation edge pixels: {np.sum(canny_steps['final_edges'] == 255)}")
    print(f"OpenCV implementation edge pixels: {np.sum(opencv_canny == 255)}")
    print(f"Difference pixels: {np.sum(difference > 0)}")
    print(f"Similarity: {(1 - np.sum(difference > 0) / img_gray.size) * 100:.2f}%")

    print("\\n=== Parameter Impact Analysis ===")
    print(f"Low threshold edges: {np.sum(canny_low == 255)} pixels")
    print(f"Standard threshold edges: {np.sum(opencv_canny == 255)} pixels")
    print(f"High threshold edges: {np.sum(canny_high == 255)} pixels")
    print(f"With blur edges: {np.sum(canny_blur == 255)} pixels")


# 手工实现Harris角点检测算法
def manual_harris_corner_detection(image, k=0.04, threshold=0.01, window_size=3):
    """
    手工实现Harris角点检测算法
    """
    print("=== Manual Harris Corner Detection Steps ===")

    # 步骤1: 计算图像梯度
    # 使用Sobel算子
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    Ix = ndimage.convolve(image.astype(np.float32), sobel_x)
    Iy = ndimage.convolve(image.astype(np.float32), sobel_y)

    print("Step 1: Gradient calculation - completed")

    # 步骤2: 计算结构张量矩阵的元素
    Ixx = Ix * Ix
    Ixy = Ix * Iy
    Iyy = Iy * Iy

    print("Step 2: Structure tensor elements calculation - completed")

    # 步骤3: 高斯加权
    sigma = 1.0
    Sxx = gaussian_filter(Ixx, sigma)
    Sxy = gaussian_filter(Ixy, sigma)
    Syy = gaussian_filter(Iyy, sigma)

    print("Step 3: Gaussian weighting - completed")

    # 步骤4: 计算Harris响应函数
    det_M = Sxx * Syy - Sxy * Sxy  # 行列式
    trace_M = Sxx + Syy  # 迹

    harris_response = det_M - k * (trace_M ** 2)

    print(f"Step 4: Harris response calculation (k={k}) - completed")

    # 步骤5: 非极大值抑制和阈值化
    # 局部最大值检测
    local_maxima = harris_response.copy()

    # 应用阈值
    threshold_value = threshold * harris_response.max()
    local_maxima[harris_response < threshold_value] = 0

    # 非极大值抑制
    corners = []
    h, w = local_maxima.shape

    for i in range(window_size, h - window_size):
        for j in range(window_size, w - window_size):
            if local_maxima[i, j] > 0:
                # 检查是否为局部最大值
                local_region = harris_response[i - window_size:i + window_size + 1,
                j - window_size:j + window_size + 1]
                if harris_response[i, j] == local_region.max():
                    corners.append((j, i))  # (x, y) 格式

    print(f"Step 5: Non-maximum suppression and thresholding - completed")
    print(f"Found {len(corners)} corner points")

    return {
        'Ix': Ix,
        'Iy': Iy,
        'Ixx': Ixx,
        'Ixy': Ixy,
        'Iyy': Iyy,
        'Sxx': Sxx,
        'Sxy': Sxy,
        'Syy': Syy,
        'det_M': det_M,
        'trace_M': trace_M,
        'harris_response': harris_response,
        'corners': corners,
        'threshold_value': threshold_value
    }


# 执行手工实现
if img is not None:
    print("Starting manual Harris corner detection...")
    harris_results = manual_harris_corner_detection(img_gray)
    print("Manual implementation completed!\\n")
# 可视化Harris角点检测的各个步骤
if img is not None:
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))

    # 第一行：原始图像和梯度
    axes[0, 0].imshow(img_gray, cmap='gray')
    axes[0, 0].set_title(TITLES['original_gray'], fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(harris_results['Ix'], cmap='gray')
    axes[0, 1].set_title(TITLES['gradient_x'], fontsize=14)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(harris_results['Iy'], cmap='gray')
    axes[0, 2].set_title(TITLES['gradient_y'], fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：结构张量元素
    axes[1, 0].imshow(harris_results['Sxx'], cmap='hot')
    axes[1, 0].set_title('Structure Tensor Sxx', fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(harris_results['Sxy'], cmap='hot')
    axes[1, 1].set_title('Structure Tensor Sxy', fontsize=14)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(harris_results['Syy'], cmap='hot')
    axes[1, 2].set_title('Structure Tensor Syy', fontsize=14)
    axes[1, 2].axis('off')

    # 第三行：Harris响应和结果
    axes[2, 0].imshow(harris_results['det_M'], cmap='hot')
    axes[2, 0].set_title('Determinant of M', fontsize=14)
    axes[2, 0].axis('off')

    axes[2, 1].imshow(harris_results['harris_response'], cmap='hot')
    axes[2, 1].set_title(TITLES['harris_response'], fontsize=14)
    axes[2, 1].axis('off')

    # 显示检测到的角点
    axes[2, 2].imshow(img_gray, cmap='gray')
    for corner in harris_results['corners']:
        circle = Circle((corner[0], corner[1]), 3, color='red', fill=False, linewidth=2)
        axes[2, 2].add_patch(circle)
    axes[2, 2].set_title(f'{TITLES["harris_corners"]} ({len(harris_results["corners"])} points)', fontsize=14)
    axes[2, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 显示Harris响应函数的统计信息
    print("\\n=== Harris Response Statistics ===")
    print(
        f"Harris response range: [{harris_results['harris_response'].min():.6f}, {harris_results['harris_response'].max():.6f}]")
    print(f"Threshold value: {harris_results['threshold_value']:.6f}")
    print(f"Positive response pixels: {np.sum(harris_results['harris_response'] > 0)}")
    print(f"Negative response pixels: {np.sum(harris_results['harris_response'] < 0)}")
    print(f"Corner points detected: {len(harris_results['corners'])}")
# OpenCV Harris实现对比和参数影响分析
if img is not None:
    # OpenCV Harris角点检测
    harris_opencv = cv2.cornerHarris(img_gray, blockSize=2, ksize=3, k=0.04)

    # 标记角点
    img_corners_opencv = img_rgb.copy()
    img_corners_opencv[harris_opencv > 0.01 * harris_opencv.max()] = [255, 0, 0]

    # 使用goodFeaturesToTrack进行对比
    corners_good = cv2.goodFeaturesToTrack(img_gray, 100, 0.01, 10)
    img_corners_good = img_rgb.copy()

    if corners_good is not None:
        corners_good = np.int32(corners_good)
        for corner in corners_good:
            x, y = corner.ravel()
            cv2.circle(img_corners_good, (x, y), 3, (0, 255, 0), -1)

    # 不同参数的Harris结果
    harris_k_low = cv2.cornerHarris(img_gray, blockSize=2, ksize=3, k=0.02)
    harris_k_high = cv2.cornerHarris(img_gray, blockSize=2, ksize=3, k=0.08)
    harris_block_large = cv2.cornerHarris(img_gray, blockSize=5, ksize=3, k=0.04)

    # 可视化对比
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 第一行：不同实现对比
    # 手工实现结果
    img_manual = img_rgb.copy()
    for corner in harris_results['corners']:
        cv2.circle(img_manual, corner, 3, (255, 0, 0), -1)

    axes[0, 0].imshow(img_manual)
    axes[0, 0].set_title(f'Manual Implementation ({len(harris_results["corners"])} corners)', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img_corners_opencv)
    axes[0, 1].set_title('OpenCV Harris', fontsize=14)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(img_corners_good)
    axes[0, 2].set_title(f'Good Features to Track ({len(corners_good) if corners_good is not None else 0} corners)',
                         fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：参数影响
    axes[1, 0].imshow(harris_k_low, cmap='hot')
    axes[1, 0].set_title('Harris k=0.02', fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(harris_k_high, cmap='hot')
    axes[1, 1].set_title('Harris k=0.08', fontsize=14)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(harris_block_large, cmap='hot')
    axes[1, 2].set_title('Harris blockSize=5', fontsize=14)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 特征值分析可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 计算特征值
    det = harris_results['det_M']
    trace = harris_results['trace_M']

    # 近似特征值计算
    discriminant = trace ** 2 - 4 * det
    discriminant = np.maximum(discriminant, 0)  # 确保非负

    lambda1 = (trace + np.sqrt(discriminant)) / 2
    lambda2 = (trace - np.sqrt(discriminant)) / 2

    # 特征值比值
    ratio = np.divide(lambda2, lambda1, out=np.zeros_like(lambda1), where=lambda1 != 0)

    axes[0].imshow(lambda1, cmap='hot')
    axes[0].set_title('Eigenvalue λ1', fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(lambda2, cmap='hot')
    axes[1].set_title('Eigenvalue λ2', fontsize=14)
    axes[1].axis('off')

    axes[2].imshow(ratio, cmap='viridis')
    axes[2].set_title('Eigenvalue Ratio (λ2/λ1)', fontsize=14)
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

    print("\\n=== Harris Parameter Analysis ===")
    print(f"OpenCV Harris max response: {harris_opencv.max():.6f}")
    print(f"Manual Harris max response: {harris_results['harris_response'].max():.6f}")
    print(f"Harris k=0.02 max response: {harris_k_low.max():.6f}")
    print(f"Harris k=0.08 max response: {harris_k_high.max():.6f}")
    print(f"Harris blockSize=5 max response: {harris_block_large.max():.6f}")
# 综合对比：边缘检测与角点检测
if img is not None:
    # 创建综合对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 第一行：边缘检测对比
    axes[0, 0].imshow(img_gray, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(canny_steps['final_edges'], cmap='gray')
    axes[0, 1].set_title('Manual Canny Edges', fontsize=14)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(cv2.Canny(img_gray, 50, 150), cmap='gray')
    axes[0, 2].set_title('OpenCV Canny Edges', fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：角点检测对比
    img_manual_corners = img_rgb.copy()
    for corner in harris_results['corners']:
        cv2.circle(img_manual_corners, corner, 3, (255, 0, 0), -1)

    axes[1, 0].imshow(img_manual_corners)
    axes[1, 0].set_title(f'Manual Harris Corners ({len(harris_results["corners"])})', fontsize=14)
    axes[1, 0].axis('off')

    # OpenCV Harris
    img_opencv_corners = img_rgb.copy()
    img_opencv_corners[harris_opencv > 0.01 * harris_opencv.max()] = [255, 0, 0]
    axes[1, 1].imshow(img_opencv_corners)
    axes[1, 1].set_title('OpenCV Harris Corners', fontsize=14)
    axes[1, 1].axis('off')

    # 边缘和角点叠加
    img_combined = img_rgb.copy()
    # 添加边缘（绿色）
    edge_mask = cv2.Canny(img_gray, 50, 150) > 0
    img_combined[edge_mask] = [0, 255, 0]
    # 添加角点（红色）
    for corner in harris_results['corners']:
        cv2.circle(img_combined, corner, 3, (255, 0, 0), -1)

    axes[1, 2].imshow(img_combined)
    axes[1, 2].set_title('Edges + Corners Combined', fontsize=14)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 性能和精度分析
    print("\\n=== Algorithm Performance Comparison ===")

    # 计算处理时间（模拟）
    import time

    # Canny边缘检测时间测试
    start_time = time.time()
    for _ in range(10):
        _ = cv2.Canny(img_gray, 50, 150)
    opencv_canny_time = (time.time() - start_time) / 10

    # Harris角点检测时间测试
    start_time = time.time()
    for _ in range(10):
        _ = cv2.cornerHarris(img_gray, blockSize=2, ksize=3, k=0.04)
    opencv_harris_time = (time.time() - start_time) / 10

    print(f"OpenCV Canny average time: {opencv_canny_time * 1000:.2f} ms")
    print(f"OpenCV Harris average time: {opencv_harris_time * 1000:.2f} ms")

    print("\\n=== Feature Statistics ===")
    print(f"Canny edge pixels: {np.sum(cv2.Canny(img_gray, 50, 150) > 0)}")
    print(f"Harris corner points: {len(harris_results['corners'])}")
    print(f"Edge density: {np.sum(cv2.Canny(img_gray, 50, 150) > 0) / img_gray.size * 100:.2f}%")
    print(f"Corner density: {len(harris_results['corners']) / img_gray.size * 100:.6f}%")
# OpenCV Canny实现对比和参数影响分析
if img is not None:
    # OpenCV实现
    opencv_canny = cv2.Canny(img_gray, 50, 150)

    # 不同参数的Canny结果
    canny_low = cv2.Canny(img_gray, 30, 100)  # 低阈值
    canny_high = cv2.Canny(img_gray, 100, 200)  # 高阈值
    canny_blur = cv2.Canny(cv2.GaussianBlur(img_gray, (5, 5), 1.5), 50, 150)  # 更强的模糊

    # 可视化对比
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 第一行：手工实现 vs OpenCV实现
    axes[0, 0].imshow(canny_steps['final_edges'], cmap='gray')
    axes[0, 0].set_title('Manual Implementation', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(opencv_canny, cmap='gray')
    axes[0, 1].set_title('OpenCV Implementation', fontsize=14)
    axes[0, 1].axis('off')

    # 差异图
    difference = np.abs(canny_steps['final_edges'].astype(int) - opencv_canny.astype(int))
    axes[0, 2].imshow(difference, cmap='hot')
    axes[0, 2].set_title('Difference Map', fontsize=14)
    axes[0, 2].axis('off')

    # 第二行：参数影响
    axes[1, 0].imshow(canny_low, cmap='gray')
    axes[1, 0].set_title('Low Threshold (30, 100)', fontsize=14)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(canny_high, cmap='gray')
    axes[1, 1].set_title('High Threshold (100, 200)', fontsize=14)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(canny_blur, cmap='gray')
    axes[1, 2].set_title('With Stronger Blur', fontsize=14)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 定量比较
    print("\\n=== Canny Implementation Comparison ===")
    print(f"Manual implementation edge pixels: {np.sum(canny_steps['final_edges'] == 255)}")
    print(f"OpenCV implementation edge pixels: {np.sum(opencv_canny == 255)}")
    print(f"Difference pixels: {np.sum(difference > 0)}")
    print(f"Similarity: {(1 - np.sum(difference > 0) / img_gray.size) * 100:.2f}%")

    print("\\n=== Parameter Impact Analysis ===")
    print(f"Low threshold edges: {np.sum(canny_low == 255)} pixels")
    print(f"Standard threshold edges: {np.sum(opencv_canny == 255)} pixels")
    print(f"High threshold edges: {np.sum(canny_high == 255)} pixels")
    print(f"With blur edges: {np.sum(canny_blur == 255)} pixels")
