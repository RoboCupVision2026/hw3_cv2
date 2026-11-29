import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from scipy.ndimage import gaussian_filter


def manual_canny_edge_detection(
    image,
    sigma=1.0,
    low_threshold=50,
    high_threshold=150):

    blurred = gaussian_filter(
        image.astype(np.float32),
        sigma=sigma)

    print("Step 1: Gaussian blur - completed")

    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    grad_x = ndimage.convolve(blurred, sobel_x) #调用卷积函数：输入数组，卷积核
    grad_y = ndimage.convolve(blurred, sobel_y) #要注意：convolve()`做卷积时，会翻转卷积核

    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2) #梯度值
    gradient_direction = np.arctan2(grad_y, grad_x) #梯度方向

    print("Step 2: Gradient calculation - completed")

    nms_result = non_maximum_suppression(
        gradient_magnitude,
        gradient_direction
    )

    print("Step 3: Non-maximum suppression - completed")

    strong_edges, weak_edges = double_threshold(
        nms_result,
        low_threshold,
        high_threshold
    )

    final_edges = edge_tracking_by_hysteresis(
        strong_edges,
        weak_edges
    )

    print("Step 4: Double threshold and edge tracking - completed")

    return {
        "blurred": blurred,
        "grad_x": grad_x,
        "grad_y": grad_y,
        "gradient_magnitude": gradient_magnitude,
        "gradient_direction": gradient_direction,
        "nms_result": nms_result,
        "strong_edges": strong_edges,
        "weak_edges": weak_edges,
        "final_edges": final_edges
    }


def non_maximum_suppression(gradient_magnitude,gradient_direction):
    """沿梯度方向比较邻居，只保留局部最大值。"""

    rows, cols = gradient_magnitude.shape
    suppressed = np.zeros_like(gradient_magnitude)

    # 将弧度转换为角度，并归入 [0, 180)
    angle = np.degrees(gradient_direction) % 180 #去除conolve操作引入的负号


    for i in range(1, rows - 1): # 最外圈保留为 0，避免访问邻居时越界
        for j in range(1, cols - 1):

            # 0°：比较左、右邻居
            if angle[i, j] < 22.5 or angle[i, j] >= 157.5:
                q = gradient_magnitude[i, j - 1]
                r = gradient_magnitude[i, j + 1]

            # 45°：比较左上、右下邻居
            #因为计算机图像（矩阵）里，原点在左上角，x轴向右，y轴向下，所以左上是(i-1,j-1)，右下是(i+1,j+1)
            elif angle[i, j] < 67.5:
                q = gradient_magnitude[i - 1, j - 1]
                r = gradient_magnitude[i + 1, j + 1]

            # 90°：比较上、下邻居
            elif angle[i, j] < 112.5:
                q = gradient_magnitude[i - 1, j]
                r = gradient_magnitude[i + 1, j]

            # 135°：比较右上、左下邻居
            else:
                q = gradient_magnitude[i - 1, j + 1]
                r = gradient_magnitude[i + 1, j - 1]

            current = gradient_magnitude[i, j]

            if current >= q and current >= r:
                suppressed[i, j] = current

    return suppressed


def double_threshold(image, low_threshold, high_threshold):
    """将像素分为强边缘、弱边缘和非边缘。"""

    strong_edges = np.zeros(image.shape, dtype=np.uint8)
    weak_edges = np.zeros(image.shape, dtype=np.uint8)

    # 强边缘标记为 255 布尔索引赋值
    strong_edges[image >= high_threshold] = 255

    # 弱边缘标记为 75 # [False, True, True, False, False] 则 weak_edges [0, 75, 75, 0, 0]
    weak_edges[(image >= low_threshold) & (image < high_threshold)] = 75
    return strong_edges, weak_edges


def edge_tracking_by_hysteresis(strong_edges, weak_edges):
    """连接边缘：如果弱边缘与强边缘相连，则保留为强边缘，否则抑制为非边缘"""

    final_edges = strong_edges.copy()
    rows, cols = final_edges.shape

    stack = [(row, col) for row, col in np.argwhere(strong_edges == 255)]

    while stack:
        row, col = stack.pop() #默认移除并返回列表最后一个元素。

        for next_row in range(max(0, row - 1), min(rows, row + 2)):
            for next_col in range(max(0, col - 1),min(cols, col + 2)):

                if weak_edges[next_row, next_col] == 75 and final_edges[next_row, next_col] != 255:
                   # 如果邻居是弱边缘且还未被标记为强边缘，则将其标记为强边缘
                    final_edges[next_row, next_col] = 255

                    # 继续从这个像素出发，追踪后续弱边缘
                    stack.append((next_row, next_col))

    return final_edges


if __name__ == "__main__":
    image = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError( "没有读到 input.jpg，请检查文件位置"  )

    # 执行 Canny 流程
    canny_steps = manual_canny_edge_detection(
        image,
        sigma=1.0,
        low_threshold=50,
        high_threshold=150  )

    
    direction_deg = (np.degrees(canny_steps["gradient_direction"]) % 180)

    # 强边缘和弱边缘合并显示
    threshold_result = (canny_steps["strong_edges"] + canny_steps["weak_edges"])

    TITLES = {
        'original_gray': 'Original Grayscale Image',
        'gaussian_blur': 'Gaussian Blur',
        'gradient_x': 'Gradient X (Gx)',
        'gradient_y': 'Gradient Y (Gy)',
        'gradient_magnitude': 'Gradient Magnitude',
        'gradient_direction': 'Gradient Direction',
        'non_max_suppression': 'Non-Maximum Suppression',
        'double_threshold': 'Double Threshold',
        'canny_result': 'Canny Edge Detection Result'
    }

    # 可视化Canny边缘检测的各个步骤
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))

    # 第一行：原始图像和预处理
    axes[0,0].imshow(image, cmap='gray')
    axes[0,0].set_title(TITLES['original_gray'], fontsize=14)
    axes[0,0].axis('off')

    axes[0,1].imshow(canny_steps['blurred'], cmap='gray')
    axes[0,1].set_title(TITLES['gaussian_blur'], fontsize=14)
    axes[0,1].axis('off')

    axes[0,2].imshow(canny_steps['gradient_magnitude'], cmap='gray')
    axes[0,2].set_title(TITLES['gradient_magnitude'], fontsize=14)
    axes[0,2].axis('off')

    # 第二行：梯度分量
    axes[1,0].imshow(canny_steps['grad_x'], cmap='gray')
    axes[1,0].set_title(TITLES['gradient_x'], fontsize=14)
    axes[1,0].axis('off')

    axes[1,1].imshow(canny_steps['grad_y'], cmap='gray')
    axes[1,1].set_title(TITLES['gradient_y'], fontsize=14)
    axes[1,1].axis('off')

    # 梯度方向可视化
    gradient_direction_deg = canny_steps['gradient_direction'] * 180 / np.pi
    axes[1,2].imshow(gradient_direction_deg, cmap='hsv')
    axes[1,2].set_title(TITLES['gradient_direction'], fontsize=14)
    axes[1,2].axis('off')

    # 第三行：边缘检测步骤
    axes[2,0].imshow(canny_steps['nms_result'], cmap='gray')
    axes[2,0].set_title(TITLES['non_max_suppression'], fontsize=14)
    axes[2,0].axis('off')

    # 双阈值结果（合并显示）
    double_threshold_result = canny_steps['strong_edges'] + canny_steps['weak_edges']
    axes[2,1].imshow(double_threshold_result, cmap='gray')
    axes[2,1].set_title(TITLES['double_threshold'], fontsize=14)
    axes[2,1].axis('off')

    axes[2,2].imshow(canny_steps['final_edges'], cmap='gray')
    axes[2,2].set_title(TITLES['canny_result'], fontsize=14)
    axes[2,2].axis('off')

    plt.tight_layout()

    # 保存各阶段对比图
    plt.savefig('canny_steps.png', dpi=150)

    # 单独保存最终的二值边缘图
    cv2.imwrite('canny_result.png', canny_steps['final_edges'])

    plt.show()

    # 显示统计信息
    print("\n=== Canny Edge Detection Statistics ===")
    print(f"Original image pixels: {image.size}")
    print(f"StroSng edge pixels: {np.sum(canny_steps['strong_edges'] == 255)}")
    print(f"Weak edge pixels: {np.sum(canny_steps['weak_edges'] == 75)}")
    print(f"Final edge pixels: {np.sum(canny_steps['final_edges'] == 255)}")
    print(f"Edge density: {np.sum(canny_steps['final_edges'] == 255) / image.size * 100:.2f}%")