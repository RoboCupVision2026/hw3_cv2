import cv2
import numpy as np
from matplotlib import pyplot as plt

def step1(path, sigma):# 滤波
    # 读取图像并转换为灰度图像
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # 高斯滤波
    blurred = cv2.GaussianBlur(img, (5, 5), sigma)

    return blurred

def step2(img):# 计算梯度幅值
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)

    # 计算梯度方向并以角度表示
    direction = np.arctan2(gy, gx) * (180 / np.pi) % 180

    return magnitude, direction

def step3(img, direction):# 非极大值抑制(NMS)
    nms = np.zeros_like(img, dtype=np.float64)

    for y in range(1, img.shape[0] - 1):
        for x in range(1, img.shape[1] - 1):
            angle = direction[y, x]

            # 根据梯度方向选择相邻像素进行比较
            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):# 0度方向
                q = img[y, x - 1]
                r = img[y, x + 1]
            elif 22.5 <= angle < 67.5:# 45度方向
                q = img[y - 1, x + 1]
                r = img[y + 1, x - 1]
            elif 67.5 <= angle < 112.5:# 90度方向
                q = img[y - 1, x]
                r = img[y + 1, x]
            else:# 135度方向
                q = img[y - 1, x - 1]
                r = img[y + 1, x + 1]

            # 如果当前像素的幅值大于等于相邻像素的幅值，则保留，否则置为0
            if img[y, x] >= q and img[y, x] >= r:
                nms[y, x] = img[y, x]

    return nms

def step4(nms):# 双阈值处理和边缘连接
    # 设置高低阈值
    high = nms.max() * 0.2
    low = high * 0.5

    result = np.zeros_like(nms, dtype=np.uint8)

    # 标记强边缘和弱边缘
    strong_i, strong_j = np.where(nms >= high)
    weak_i, weak_j = np.where((nms >= low) & (nms < high))

    # 将强边缘和弱边缘标记为不同的值
    result[strong_i, strong_j] = 255
    result[weak_i, weak_j] = 75

    # 边缘连接
    for y in range(1, result.shape[0] - 1):
        for x in range(1, result.shape[1] - 1):
            if result[y, x] == 75:
                # 检查8邻域是否有强边缘
                if ((result[y + 1, x - 1] == 255) or (result[y + 1, x] == 255) or (result[y + 1, x + 1] == 255)
                    or (result[y, x - 1] == 255) or (result[y, x + 1] == 255)
                    or (result[y - 1, x - 1] == 255) or (result[y - 1, x] == 255) or (result[y - 1, x + 1] == 255)):
                    result[y, x] = 255
                else:
                    result[y, x] = 0

    return result

def visualize(img1, img2, img3):#展示结果
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('梯度图')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(img2, cmap='gray')
    plt.title('NMS')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(img3, cmap='gray')
    plt.title('边缘连接')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("./hw3-cv2-刘奇玮/Canny.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    # 输入图像路径和高斯滤波的sigma值
    img_path = input("请输入图像路径：")
    sigma = float(input("请输入高斯滤波的sigma值："))

    # 步骤1: 高斯滤波
    blurred_img = step1(img_path, sigma)

    # 步骤2: 计算梯度幅值和方向
    magnitude, direction = step2(blurred_img)

    # 步骤3: 非极大值抑制(NMS)
    nms_result = step3(magnitude, direction)

    # 步骤4: 双阈值处理和边缘连接
    final_edges = step4(nms_result)

    # 可视化结果
    visualize(magnitude, nms_result, final_edges)