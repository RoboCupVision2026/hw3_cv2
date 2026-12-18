# -*- coding: utf-8 -*-
"""
homework3 第 2 题：手动实现 Canny 边缘检测算法

Canny 五步：
    1. 高斯滤波降噪
    2. 计算梯度（Sobel 算子，同第一题）
    3. 非极大值抑制（NMS）：沿梯度方向只保留局部最大值，把粗边缘细化为 1 像素
    4. 双阈值检测：幅值 >= 高阈值 → 强边缘；介于两阈值之间 → 弱边缘；其余丢弃
    5. 边缘连接（滞后阈值）：弱边缘只有与强边缘连通时才保留，
       用于连接被高阈值打断的边缘，并滤除孤立的噪声弱边缘

说明：按要求允许调用 opencv 库函数（GaussianBlur / filter2D 等），
Canny 的算法流程（NMS、双阈值、滞后连接）为手动实现。
"""

import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 让 matplotlib 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图像路径（绝对路径，避免工作目录问题）
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lena.jpg')


def gaussian_blur(image, sigma=1.0):
    """
    步骤 1：高斯滤波降噪。
    Canny 对噪声敏感（噪声会产生大梯度的假边缘），先用高斯平滑抑制噪声。
    5x5 核配 sigma=1.0 是常见组合，核尺寸必须为奇数。
    """
    return cv2.GaussianBlur(image, (5, 5), sigmaX=sigma)


def compute_gradient(image):
    """
    步骤 2：用 Sobel 算子计算梯度幅值和方向（同第一题）。
    返回 (magnitude, angle)，angle 为弧度，范围 -π ~ π。
    """
    # Sobel X/Y 核：平滑向量 [1,2,1] 与差分向量 [-1,0,1] 的外积
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    # 位深必须用 CV_32F：梯度有正有负，uint8 会把负值截断
    grad_x = cv2.filter2D(image, cv2.CV_32F, sobel_x)
    grad_y = cv2.filter2D(image, cv2.CV_32F, sobel_y)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)  # 梯度幅值 = 边缘强度
    angle = np.arctan2(grad_y, grad_x)              # 梯度方向（垂直于边缘方向）
    return magnitude, angle


def non_maximum_suppression(magnitude, angle):
    """
    步骤 3：非极大值抑制（NMS）。
    Sobel 得到的边缘是"带状"的（数像素宽）。NMS 沿梯度方向检查：
    当前像素幅值若不是该方向上的局部最大值，就置 0 —— 只保留"山脊"
    最顶峰，从而得到 1 像素宽的细边缘。

    梯度方向是无向的（0° 和 180° 是同一条直线），因此先把角度映射到
    [0, 180)，再量化到 4 个方向（0°、45°、90°、135°），每个方向对应
    一对邻居，比较当前像素与这两个邻居的幅值。
    """
    h, w = magnitude.shape
    result = np.zeros_like(magnitude)

    # 弧度 -> 角度，负角映射到 [0, 180)
    deg = np.rad2deg(angle)
    deg[deg < 0] += 180

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            a = deg[i, j]
            # 0°（梯度方向水平）：比较左右邻居
            if (0 <= a < 22.5) or (157.5 <= a < 180):
                n1, n2 = magnitude[i, j - 1], magnitude[i, j + 1]
            # 45°：比较对角线邻居
            elif 22.5 <= a < 67.5:
                n1, n2 = magnitude[i + 1, j - 1], magnitude[i - 1, j + 1]
            # 90°（梯度方向竖直）：比较上下邻居
            elif 67.5 <= a < 112.5:
                n1, n2 = magnitude[i - 1, j], magnitude[i + 1, j]
            # 135°：比较另一条对角线邻居
            else:  # 112.5 <= a < 157.5
                n1, n2 = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]
            # 当前像素是局部最大值才保留
            if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
                result[i, j] = magnitude[i, j]
    return result


def double_threshold(nms, low, high):
    """
    步骤 4：双阈值检测。
    - 幅值 >= high       ：强边缘（255），确定是边缘
    - low <= 幅值 < high ：弱边缘（75），候选点，交给步骤 5 裁决
    - 幅值 < low         ：非边缘（0），直接丢弃
    用两个阈值而不是一个：高阈值保证边缘可信（宁缺毋滥），低阈值保留
    "可能是边缘"的像素，留给滞后连接补齐断口。
    """
    strong = np.zeros_like(nms, dtype=np.uint8)
    weak = np.zeros_like(nms, dtype=np.uint8)
    strong[nms >= high] = 255
    weak[(nms >= low) & (nms < high)] = 75
    return strong, weak


def edge_tracking(strong, weak):
    """
    步骤 5：边缘连接（滞后阈值）。
    规则：弱边缘只有与强边缘"连通"（8 邻域可达）时才升级为强边缘。
    实现：BFS 扩散——把所有强边缘点入队，逐个向 8 邻域扩散，吸收遇到的
    弱边缘点并继续扩散。这样既能连接被高阈值打断的弱边缘，又能丢弃
    孤立的噪声弱边缘（它们连不到任何强边缘）。
    """
    edges = strong.copy()
    h, w = strong.shape
    # 初始队列：所有强边缘点
    queue = [tuple(p) for p in np.argwhere(strong == 255)]
    visited = np.zeros((h, w), dtype=bool)

    while queue:
        i, j = queue.pop()
        if visited[i, j]:
            continue
        visited[i, j] = True
        # 检查 8 邻域
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w and not visited[ni, nj]:
                    if weak[ni, nj] == 75:      # 邻域是弱边缘 → 吸收为强边缘
                        edges[ni, nj] = 255
                        queue.append((ni, nj))  # 继续向四周扩散
    return edges


def canny(image, sigma=1.0, low=50, high=150):
    """把 Canny 五步串起来，返回最终边缘图。"""
    blurred = gaussian_blur(image, sigma)            # 1. 高斯降噪
    magnitude, angle = compute_gradient(blurred)     # 2. 梯度计算
    nms = non_maximum_suppression(magnitude, angle)  # 3. 非极大值抑制
    strong, weak = double_threshold(nms, low, high)  # 4. 双阈值
    edges = edge_tracking(strong, weak)              # 5. 滞后连接
    return edges


def main():
    # 读图并转灰度
    img = cv2.imread(IMAGE_PATH)
    assert img is not None, f"无法读取图像 '{IMAGE_PATH}'，请检查文件是否存在"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 手动实现 Canny
    edges = canny(gray)

    # 与 OpenCV 对比验证。
    # 注意：cv2.Canny 默认用 L1 范数（|Gx|+|Gy|），这里传 L2gradient=True
    # 让它也用 sqrt(Gx²+Gy²)，与手动实现同一套范数，结果才具可比性。
    cv_edges = cv2.Canny(gray, 50, 150, L2gradient=True)
    diff_pixels = np.sum(edges != cv_edges)
    print(f"手动 Canny 与 cv2.Canny 不同像素数: {diff_pixels} / {gray.size} "
          f"({diff_pixels / gray.size * 100:.2f}%)")

    # 计算中间步骤结果用于可视化
    blurred = gaussian_blur(gray)
    magnitude, angle = compute_gradient(blurred)
    nms = non_maximum_suppression(magnitude, angle)
    strong, weak = double_threshold(nms, 50, 150)

    # 可视化：每一步的输出
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title('原图（灰度）')
    axes[0, 1].imshow(blurred, cmap='gray')
    axes[0, 1].set_title('步骤1: 高斯滤波')
    axes[0, 2].imshow(magnitude, cmap='gray')
    axes[0, 2].set_title('步骤2: 梯度幅值')

    axes[1, 0].imshow(nms, cmap='gray')
    axes[1, 0].set_title('步骤3: 非极大值抑制（细化）')
    axes[1, 1].imshow(strong + weak, cmap='gray')
    axes[1, 1].set_title('步骤4: 双阈值（亮=强边缘 灰=弱边缘）')
    axes[1, 2].imshow(edges, cmap='gray')
    axes[1, 2].set_title('步骤5: 最终边缘')

    for ax in axes.flat:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('canny_result.png', dpi=150, bbox_inches='tight')  # 保存结果图
    plt.show()


if __name__ == '__main__':
    main()
