# -*- coding: utf-8 -*-
# homework3 第 3 题：手动实现 Harris 角点检测算法

import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 让 matplotlib 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图像路径（绝对路径，避免工作目录问题）
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lena.jpg')


def compute_gradient(image):
    # 步骤 1：Sobel 算子计算梯度 Ix、Iy，位深 CV_32F 保留负梯度
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    ix = cv2.filter2D(image, cv2.CV_32F, sobel_x)
    iy = cv2.filter2D(image, cv2.CV_32F, sobel_y)
    return ix, iy


def structure_tensor(ix, iy, sigma=1.0):
    # 步骤 2：结构张量 M = [[Ix², Ix·Iy], [Ix·Iy, Iy²]]，元素做高斯加权
    ixx = ix * ix
    ixy = ix * iy
    iyy = iy * iy
    # 高斯滤波 = 局部加权求和，离中心越近权重越大
    sxx = cv2.GaussianBlur(ixx, (5, 5), sigmaX=sigma)
    sxy = cv2.GaussianBlur(ixy, (5, 5), sigmaX=sigma)
    syy = cv2.GaussianBlur(iyy, (5, 5), sigmaX=sigma)
    return sxx, sxy, syy


def harris_response(sxx, sxy, syy, k=0.04):
    # 步骤 3：响应函数 R = det(M) - k·trace(M)²（R>0 角点 / R<0 边缘 / |R|≈0 平坦）
    # 用 float64 计算：det 与 k·trace² 都是 10^13 量级，float32 只有 7 位
    # 有效数字，直接相减会因"灾难性消减"损失精度
    sxx = sxx.astype(np.float64)
    sxy = sxy.astype(np.float64)
    syy = syy.astype(np.float64)
    det = sxx * syy - sxy * sxy    # 行列式 = λ1·λ2
    trace = sxx + syy              # 迹 = λ1 + λ2
    return det - k * trace * trace


def find_corners(response, threshold_ratio=0.01, window_size=3):
    # 步骤 4：阈值化 + 非极大值抑制，返回 [(x, y), ...] 角点坐标列表
    thresh = threshold_ratio * response.max()
    h, w = response.shape
    corners = []
    for i in range(window_size, h - window_size):
        for j in range(window_size, w - window_size):
            if response[i, j] < thresh:
                continue
            # 检查 (2*window_size+1)x(2*window_size+1) 邻域内的最大值
            region = response[i - window_size:i + window_size + 1,
                              j - window_size:j + window_size + 1]
            if response[i, j] == region.max():
                corners.append((j, i))  # (x, y) 格式
    return corners


def harris(image, k=0.04, threshold_ratio=0.01, window_size=3):
    # 把 Harris 流程串起来，返回 (response, corners)
    ix, iy = compute_gradient(image)                    # 1. 梯度
    sxx, sxy, syy = structure_tensor(ix, iy)            # 2. 结构张量
    response = harris_response(sxx, sxy, syy, k)        # 3. 响应函数
    corners = find_corners(response, threshold_ratio, window_size)  # 4. 角点筛选
    return response, corners


def to_display(arr):
    # 把 float32 梯度图转成 uint8 显示图：取绝对值再归一化到 0~255
    arr = np.abs(arr)
    arr_min, arr_max = arr.min(), arr.max()
    return ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)


def main():
    # 读图并转灰度
    img = cv2.imread(IMAGE_PATH)
    assert img is not None, f"无法读取图像 '{IMAGE_PATH}'，请检查文件是否存在"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 手动实现 Harris
    response, corners = harris(gray)
    print(f"Harris 响应范围: [{response.min():.2f}, {response.max():.2f}]")
    print(f"检测到角点数: {len(corners)}")

    # 与 OpenCV 对比。注意：cv2.cornerHarris 内部对响应做了缩放（绝对数值
    # 远小于手动实现），因此只对比角点分布形态，不比绝对值。
    cv_response = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    print(f"cv2.cornerHarris 最大响应: {cv_response.max():.2e} "
          f"(手动实现: {response.max():.2e})")

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # 第一行：原图与中间量
    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title('原图（灰度）')
    axes[0, 1].imshow(to_display(compute_gradient(gray)[0]), cmap='gray')
    axes[0, 1].set_title('梯度 Ix')
    axes[0, 2].imshow(to_display(compute_gradient(gray)[1]), cmap='gray')
    axes[0, 2].set_title('梯度 Iy')

    # 第二行：响应图与角点结果
    axes[1, 0].imshow(response, cmap='hot')
    axes[1, 0].set_title('Harris 响应图 R（亮处为角点）')

    # 手动实现结果：在原图上画圈标记角点
    img_manual = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    for (x, y) in corners:
        cv2.circle(img_manual, (x, y), 3, (255, 0, 0), 1)
    axes[1, 1].imshow(img_manual)
    axes[1, 1].set_title(f'手动 Harris（{len(corners)} 个角点）')

    # OpenCV 对比：响应超过阈值处标红（先膨胀让标记更醒目）
    img_cv = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    cv_response_dil = cv2.dilate(cv_response, None)
    img_cv[cv_response_dil > 0.01 * cv_response_dil.max()] = [255, 0, 0]
    axes[1, 2].imshow(img_cv)
    axes[1, 2].set_title('cv2.cornerHarris 对比')

    for ax in axes.flat:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('harris_result.png', dpi=150, bbox_inches='tight')  # 保存结果图
    plt.show()


if __name__ == '__main__':
    main()
