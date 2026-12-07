import cv2
import numpy as np
import matplotlib.pyplot as plt

def manual_canny(image_path, sigma=1.4, low_threshold=20, high_threshold=60):
    # 步骤1：高斯滤波
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    blurred = cv2.GaussianBlur(img, (5, 5), sigma)
    
    # 步骤2：一阶差分求梯度幅值与方向
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    angle = np.arctan2(grad_y, grad_x) * 180. / np.pi
    angle[angle < 0] += 180 # 转换为 0-180 度
    
    # 步骤3：非极大值抑制 (NMS)
    M, N = magnitude.shape
    nms_image = np.zeros((M, N), dtype=np.float32)
    
    for i in range(1, M-1):
        for j in range(1, N-1):
            q, r = 255, 255
            # 根据梯度方向确定相邻像素
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q, r = magnitude[i, j+1], magnitude[i, j-1]
            elif (22.5 <= angle[i, j] < 67.5):
                q, r = magnitude[i+1, j-1], magnitude[i-1, j+1]
            elif (67.5 <= angle[i, j] < 112.5):
                q, r = magnitude[i+1, j], magnitude[i-1, j]
            elif (112.5 <= angle[i, j] < 157.5):
                q, r = magnitude[i-1, j-1], magnitude[i+1, j+1]
                
            # 抑制非极大值
            if (magnitude[i, j] >= q) and (magnitude[i, j] >= r):
                nms_image[i, j] = magnitude[i, j]
            else:
                nms_image[i, j] = 0
                
    # 步骤4：双阈值检测与边缘连接
    strong_edges = (nms_image > high_threshold)
    weak_edges = (nms_image >= low_threshold) & (nms_image <= high_threshold)
    
    # 简单的边缘连接逻辑 (强边缘8邻域内的弱边缘保留)
    final_edges = strong_edges.copy()
    M, N = final_edges.shape
    for i in range(1, M-1):
        for j in range(1, N-1):
            if weak_edges[i, j]:
                # 检查8邻域是否有强边缘
                if np.any(strong_edges[i-1:i+2, j-1:j+2]):
                    final_edges[i, j] = True

    # 可视化
    plt.figure(figsize=(16, 4))
    plt.subplot(1, 4, 1), plt.imshow(img, cmap='gray'), plt.title('Original'), plt.axis('off')
    plt.subplot(1, 4, 2), plt.imshow(magnitude, cmap='gray'), plt.title('Gradient Magnitude'), plt.axis('off')
    plt.subplot(1, 4, 3), plt.imshow(nms_image, cmap='gray'), plt.title('NMS Result'), plt.axis('off')
    plt.subplot(1, 4, 4), plt.imshow(final_edges, cmap='gray'), plt.title('Final Edges'), plt.axis('off')
    plt.tight_layout()
    plt.savefig('images/task2_canny_result.png')
    plt.show()

if __name__ == '__main__':
    manual_canny('images/lena.jpg')
