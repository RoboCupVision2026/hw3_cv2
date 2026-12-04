#实现canny

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from collections import deque

from sobel import load_image, sobel

def nms(magnitude,direction):
    h,w = magnitude.shape

    #映射到四个方向
    quantized = ((direction+22.5) // 45 * 45) % 180 #分四组，157.5-0-22.5,22.5-62.5...

    #构建输出矩阵
    output = np.zeros_like(magnitude)

    for i in range(1,h-1):#不过这里并没有处理边界
        for j in range(1,w-1):

            angle = quantized[i,j]
            current = magnitude[i,j]

            if angle == 0:
                a = magnitude[i,j-1]
                b = magnitude[i,j+1]
            elif angle == 45:
                a = magnitude[i-1,j-1]
                b = magnitude[i+1,j+1]
            elif angle == 90:
                a = magnitude[i-1,j]
                b = magnitude[i+1,j]
            else:
                a = magnitude[i-1,j+1]
                b = magnitude[i+1,j-1]

            #判断极大值
            if current >= a and current >= b:
                output[i,j] = current

    return output


def double_threshold(suppressed, low=50, high=150):
    
    #创建输出矩阵
    output = np.zeros(suppressed.shape, dtype=np.uint8)

    #强边缘
    output[suppressed >= high] = 255

    #弱边缘
    output[(suppressed >= low) & (suppressed < high)] = 75

    return output

def hysteresis(thresholded):
    h,w = thresholded.shape

    #使用双阈值的结果
    output = thresholded.copy()

    #接下来bfs来判断连接
    queue = deque()

    rows,cols = np.where(output == 255)

    for i,j in zip(rows,cols):#zip会把他们组合成元组
        queue.append((i,j))
    #bfs
    while queue:#接下来如果走到了弱边缘，会修改他的值为255,因此不需要visited
        i,j = queue.popleft()

        for di in [-1,0,1]:
            for dj in [-1,0,1]:

                if di == 0 and dj == 0:
                    continue

                ni = i + di
                nj = j + dj
                
                if output[ni,nj] == 75:
                        output[ni,nj] = 255
                        queue.append((ni,nj))

    #删除剩下的弱边缘
    output[output == 75] = 0

    return output
                        

def canny(image,low=50,high=150):

    #先高斯滤波
    blurred = cv2.GaussianBlur(image,(5,5),1.4)

    #计算梯度，使用已经写好的sobel
    gx,gy,magnitude = sobel(blurred)
    #需要转换成角度
    direction = np.rad2deg(np.arctan2(gy,gx))
    direction = direction % 180

    #nms
    suppressed = nms(magnitude,direction)

    #双阈值检测
    thresholded = double_threshold(suppressed, low, high)

    #边缘连接
    edges = hysteresis(thresholded)

    return blurred,magnitude,direction,suppressed,thresholded,edges


def main():
    image = load_image()

    #双阈值
    low, high = 50, 150

    #手动实现的Canny
    blurred, magnitude, direction, suppressed, thresholded, edges = canny(
        image, low, high
    )

    #OpenCV Canny
    cv_edges = cv2.Canny(blurred, low, high, L2gradient=True)

    #统一梯度幅值显示范围
    vmax = max(float(np.max(magnitude)), 1.0)

    plt.figure(figsize=(16, 8))

    #原始图像
    plt.subplot(2, 4, 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("Original Image")
    plt.axis("off")

    #高斯滤波
    plt.subplot(2, 4, 2)
    plt.imshow(blurred, cmap="gray", vmin=0, vmax=255)
    plt.title("Gaussian Blur")
    plt.axis("off")

    #梯度幅值
    plt.subplot(2, 4, 3)
    plt.imshow(magnitude, cmap="gray", vmin=0, vmax=vmax)
    plt.title("Gradient Magnitude")
    plt.axis("off")

    #梯度方向
    plt.subplot(2, 4, 4)
    plt.imshow(direction, cmap="hsv", vmin=0, vmax=180)
    plt.title("Gradient Direction")
    plt.colorbar()
    plt.axis("off")

    #非极大值抑制
    plt.subplot(2, 4, 5)
    plt.imshow(suppressed, cmap="gray", vmin=0, vmax=vmax)
    plt.title("After NMS")
    plt.axis("off")

    #双阈值检测
    plt.subplot(2, 4, 6)
    plt.imshow(thresholded, cmap="gray", vmin=0, vmax=255)
    plt.title("Double Threshold")
    plt.axis("off")

    #手动实现的Canny
    plt.subplot(2, 4, 7)
    plt.imshow(edges, cmap="gray", vmin=0, vmax=255)
    plt.title("Manual Canny")
    plt.axis("off")

    #OpenCV Canny
    plt.subplot(2, 4, 8)
    plt.imshow(cv_edges, cmap="gray", vmin=0, vmax=255)
    plt.title("OpenCV Canny")
    plt.axis("off")

    #保存
    save_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(save_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "canny.png"), dpi=150)


if __name__ == "__main__":
    main()