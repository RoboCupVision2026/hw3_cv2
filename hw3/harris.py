#harris

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sobel import load_image, sobel

def harris(image,k=0.04):

    #获取梯度
    gx,gy,occ = sobel(image)

    #计算梯度的乘积
    Ixx = gx ** 2
    Ixy = gx * gy
    Iyy = gy ** 2

    #高斯滤波
    A = cv2.GaussianBlur(Ixx,(5,5),1.4)
    B = cv2.GaussianBlur(Ixy,(5,5),1.4)
    C = cv2.GaussianBlur(Iyy,(5,5),1.4)

    det = A*C - B**2
    trace = A + C

    #harris响应
    R = det - k * trace ** 2

    return R #这个R就是我们获得的每个点计算出来R的矩阵

def harris_nms(R,threshold_ratio=0.01):
    threshold = threshold_ratio * np.max(R)

    #取3*3范围内最大值
    local_max = cv2.dilate(R,np.ones((3,3),dtype=np.uint8))

    #需同时满足阈值和局部最大值条件
    mask = (R > threshold) & (R == local_max) & (R > 0)

    #忽略最外层像素
    mask[[0,-1],:] = False
    mask[:,[0,-1]] = False

    return mask

def main():
    image = load_image()

    #计算Harris矩阵
    R = harris(image)

    #阈值筛选和nms
    mask = harris_nms(R, threshold_ratio=0.01)

    #RGB格式
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    #绘制角点
    rows, cols = np.where(mask)

    for i, j in zip(rows, cols):
        cv2.circle(result, (j, i), 3, (255, 0, 0), -1)

    print("检测到的角点数量:", np.count_nonzero(mask))

    # 可视化
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(R, cmap="coolwarm")
    plt.title("Harris Response")
    plt.colorbar()
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Corner Mask")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(result)
    plt.title("Harris Corner Detection")
    plt.axis("off")

    #保存结果
    save_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(save_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "harris.png"), dpi=150)


if __name__ == "__main__":
    main()