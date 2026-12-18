import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 让 matplotlib 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 要处理的图像
IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lena.jpg')


def sobel_filter(image):
    # Sobel X 核：左右两列差分，检测竖直边缘
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    # Sobel Y 核：上下两行差分，检测水平边缘（Gx 的转置）
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    # 卷积滤波：ddepth 必须用 CV_32F，否则负梯度会被 uint8 截断
    grad_x = cv2.filter2D(image, cv2.CV_32F, sobel_x)
    grad_y = cv2.filter2D(image, cv2.CV_32F, sobel_y)
    # 梯度幅值与方向
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    angle = np.arctan2(grad_y, grad_x)
    return grad_x, grad_y, magnitude, angle


def to_display(arr):
    arr = np.abs(arr)
    arr = (arr - arr.min()) / (arr.max() - arr.min()) * 255
    return arr.astype(np.uint8)

def main():
    # 1. 读图：BGR -> RGB（显示用）和灰度（滤波输入）
    image = cv2.imread(IMAGE_PATH)
    # imread 读不到文件时返回 None（不报错），所以要主动检查，报错信息才清晰
    assert image is not None, f"无法读取图像 '{IMAGE_PATH}'，请检查文件是否存在"
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 2. Sobel 滤波，打印各结果范围（负梯度被保留说明位深正确）
    grad_x, grad_y, magnitude, angle = sobel_filter(image_gray)
    print(f"grad_x range: [{grad_x.min():.2f}, {grad_x.max():.2f}]")
    print(f"grad_y range: [{grad_y.min():.2f}, {grad_y.max():.2f}]")
    print(f"magnitude range: [{magnitude.min():.2f}, {magnitude.max():.2f}]")
    print(f"angle range: [{angle.min():.2f}, {angle.max():.2f}]")
    # 3. 与 OpenCV 自带 Sobel 对比，验证手动实现的核是否正确
    grad_x_cv2 = cv2.Sobel(image_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y_cv2 = cv2.Sobel(image_gray, cv2.CV_32F, 0, 1, ksize=3)
    # "对比" = 两个矩阵逐像素相减 → 取绝对值 → 求最大差值
    # 差值 ≈ 0 说明手动定义的核与 OpenCV 自带的完全一致
    diff_x = np.abs(grad_x - grad_x_cv2).max()
    diff_y = np.abs(grad_y - grad_y_cv2).max()
    print(f"与 cv2.Sobel 的最大差值: Gx={diff_x:.4f}, Gy={diff_y:.4f}（≈0 即验证通过）")
    # 4. 可视化：原图 | 灰度图 | Gx | Gy | 幅值 | 方向
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title('Original')
    axes[0, 1].imshow(image_gray, cmap='gray')
    axes[0, 1].set_title('Grayscale')
    axes[0, 2].imshow(to_display(grad_x), cmap='gray')
    axes[0, 2].set_title('Gx')
    axes[1, 0].imshow(to_display(grad_y), cmap='gray')
    axes[1, 0].set_title('Gy')
    axes[1, 1].imshow(to_display(magnitude), cmap='gray')
    axes[1, 1].set_title('Magnitude')
    # 方向图不能走 to_display（里面取了绝对值，会丢失符号）
    # 正确做法：把 [-π, π] 平移到 [0, 2π] 再归一化到 [0, 1]
    # hsv 色环首尾都是红色 → ±π 方向（同一条直线）颜色闭合
    angle_norm = (angle + np.pi) / (2 * np.pi)
    axes[1, 2].imshow(angle_norm, cmap='hsv')
    axes[1, 2].set_title('Angle (direction)')

    # 去掉所有子图的坐标轴刻度
    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('sobel_result.png', dpi=150, bbox_inches='tight')  # 保存结果图
    plt.show()


if __name__ == '__main__':
    main()
    
