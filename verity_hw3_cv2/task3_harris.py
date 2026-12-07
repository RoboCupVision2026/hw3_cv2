import cv2
import numpy as np
import matplotlib.pyplot as plt

def manual_harris(image_path, block_size=3, k=0.04, threshold_ratio=0.01):
    # 1. 读取图像并转为灰度图
    img = cv2.imread(image_path)
    if img is None:
        print("图片读取失败，请检查路径！")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    
    # 2. 高斯滤波
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    
    # 3. 计算梯度 Ix, Iy 及其乘积
    Ix = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    Ix2 = Ix * Ix
    Iy2 = Iy * Iy
    Ixy = Ix * Iy
    
    # 4. 对梯度乘积进行高斯滤波 (窗口大小)
    kernel_size = (block_size, block_size)
    Sx2 = cv2.GaussianBlur(Ix2, kernel_size, 0)
    Sy2 = cv2.GaussianBlur(Iy2, kernel_size, 0)
    Sxy = cv2.GaussianBlur(Ixy, kernel_size, 0)
    
    # 5 & 6. 构造矩阵 M 并计算响应函数 R
    det_M = (Sx2 * Sy2) - (Sxy * Sxy)
    trace_M = Sx2 + Sy2
    R = det_M - k * (trace_M ** 2)
    
    # 7. 阈值判断 (使用原始 R 值的相对阈值)
    R_thresh = R > threshold_ratio * R.max()
    
    # 8. 非极大值抑制 (完全保留最开始的严格相等逻辑)
    dilated_R = cv2.dilate(R, None)
    corners = (R == dilated_R) & R_thresh
    
    # 9. 可视化
    result_img = img.copy()
    
    # 【唯一修改的地方】：将原来的 result_img[corners] = [0, 0, 255] 换成画空心圆
    y_coords, x_coords = np.where(corners)
    for y, x in zip(y_coords, x_coords):
        # radius=2 表示圆的大小（你可以自己调），thickness=1 表示画空心圆（不涂满）
        cv2.circle(result_img, (x, y), radius=2, color=(0, 0, 255), thickness=1)
        
    return result_img

if __name__ == '__main__':
    # 请换成你本地的图片路径
    img_path = 'images/chessboard.jpg' 
    sizes = [3, 5, 9]
    
    plt.figure(figsize=(15, 5))
    for i, size in enumerate(sizes):
        res = manual_harris(img_path, block_size=size)
        if res is not None:
            plt.subplot(1, 3, i+1)
            # 注意：OpenCV 读入是 BGR，Matplotlib 显示需要转为 RGB
            plt.imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
            plt.title(f'Window Size: {size}x{size}')
            plt.axis('off')
    plt.tight_layout()
    plt.savefig('images/task3_harris_result.png')
    plt.show()
