import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def read_gray(path):#灰度读取图像
    img = Image.open(path).convert('L')
    return np.array(img, dtype=np.int32)

def sobel(img):#sobel算子滤波
    # 定义Sobel算子
    sobel_x = np.array([[1, 0, -1],
                         [2, 0, -2],
                         [1, 0, -1]], dtype=np.int32)
    sobel_y = np.array([[1, 2, 1],
                         [0, 0, 0],
                         [-1, -2, -1]], dtype=np.int32)
    
    # 创建一个与输入图像大小相同的结果图像
    result = np.zeros_like(img, dtype=np.int32)
    
    # 对图像进行卷积操作
    for i in range(1, img.shape[0] - 1):
        for j in range(1, img.shape[1] - 1):
            # 分别计算横纵卷积结果
            gx = np.sum(sobel_x * img[i-1:i+2, j-1:j+2])
            gy = np.sum(sobel_y * img[i-1:i+2, j-1:j+2])
            # 计算梯度幅值
            result[i, j] = np.sqrt(gx**2 + gy**2)

    # 将梯度值归一化到0-255范围
    result = (result / np.max(result) * 255).astype(np.uint8)

    return result

def visualize(result, title):#展示结果
    plt.imshow(result, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    # 读取图像
    img_path = input("请输入图像路径：")
    img = read_gray(img_path)
    
    # 对图像进行Sobel滤波
    result = sobel(img)
    
    # 可视化结果
    visualize(result, "Sobel")

    # 保存结果图像
    output_path = "./hw3-cv2-刘奇玮/sobel_result.png"
    Image.fromarray(result).save(output_path)