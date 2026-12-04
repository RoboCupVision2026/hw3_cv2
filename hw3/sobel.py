#sobel

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_image(folder_path="./hw3/images"):
    
    for filename in ["test.png", "test.jpg"]:
        path = os.path.join(folder_path, filename)

        if os.path.isfile(path):
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)#读取，灰度化，并构建矩阵

            if image is not None:
                return image

    raise FileNotFoundError("未找到可读取的 test.png 或 test.jpg")

def convolution(image,kernel):
    
    image = image.astype(np.float32)

    height,width = image.shape

    #填充
    padded = np.pad(image,1,mode="edge")#numpy自己的填充方式

    #创建输出矩阵
    output = np.zeros((height,width),dtype=np.float32)

    #卷积操作
    for i in range(height):
        for j in range(width):
            region = padded[i:i+3,j:j+3]
            output[i,j] = np.sum(region*kernel)

    return output


def sobel(image):

    #kernel_x
    kernel_x = np.array(
        [
            [-1,0,1],
            [-2,0,2],
            [-1,0,1]
        ],dtype=np.float32
    )

    #kernel_y
    kernel_y = np.array(
        [
            [-1,-2,-1],
            [0,0,0],
            [1,2,1]
        ],dtype=np.float32
    )

    #算梯度
    gx = convolution(image,kernel_x)
    gy = convolution(image,kernel_y)

    #算向量长度
    mag = np.sqrt(gx**2+gy**2)

    return gx,gy,mag

def visualize(image, gx, gy, magnitude,filename, save_dir="./hw3/results"):
   
    #可视化 Sobel 滤波结果，并保存图片。
    
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 8))

    vmax = max(float(np.max(magnitude)), 1.0)

    #原始图像
    plt.subplot(2, 2, 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("Original Image")
    plt.axis("off")

    #x方向梯度
    plt.subplot(2, 2, 2)
    plt.imshow(np.abs(gx), cmap="gray", vmin=0, vmax=vmax)
    plt.title("Sobel X")
    plt.axis("off")

    #y方向梯度
    plt.subplot(2, 2, 3)
    plt.imshow(np.abs(gy), cmap="gray", vmin=0, vmax=vmax)
    plt.title("Sobel Y")
    plt.axis("off")

    #梯度幅值
    plt.subplot(2, 2, 4)
    plt.imshow(magnitude, cmap="gray", vmin=0, vmax=vmax)
    plt.title("Gradient Magnitude")
    plt.axis("off")

    plt.suptitle(filename)
    plt.tight_layout()

    save_path = os.path.join(
        save_dir, filename + "_sobel.png"
    )

    plt.savefig(save_path, dpi=150)

def main():
    # 读取图像
    image = load_image()

    # 输出图像基本信息
    print("图像尺寸:", image.shape)
    print("数据类型:", image.dtype)

    # 计算Sobel梯度
    gx, gy, magnitude = sobel(image)

    # 可视化结果
    visualize(image, gx, gy, magnitude, "test")

if __name__ == "__main__":
    main()