import cv2
import numpy as np
import matplotlib.pyplot as plt

def sobel_edge_detection(image_path):
    # 1. 读取图像并转为灰度图
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("请检查图片路径！")
        return

    # 2. 使用 Sobel 算子计算 X 和 Y 方向的梯度
    # ksize=3 表示使用 3x3 的 Sobel 核
    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # 3. 计算梯度幅值 (转换为 uint8 类型以便显示)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    grad_mag = cv2.convertScaleAbs(grad_mag)

    # 4. 可视化结果
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1), plt.imshow(img, cmap='gray'), plt.title('Original')
    plt.axis('off')
    plt.subplot(1, 3, 2), plt.imshow(cv2.convertScaleAbs(grad_x), cmap='gray'), plt.title('Sobel X')
    plt.axis('off')
    plt.subplot(1, 3, 3), plt.imshow(grad_mag, cmap='gray'), plt.title('Sobel Magnitude')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('images/task1_sobel_result.png') # 保存结果图
    plt.show()

if __name__ == '__main__':
    # 请替换为你本地的图片路径
    sobel_edge_detection('images/lena.jpg') 
