import cv2
import numpy as np
import matplotlib.pyplot as plt

def step1(path, sigma):# 滤波
    # 读取图像并转换为灰度图像
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # 高斯滤波
    blurred = cv2.GaussianBlur(img, (3, 3), sigma)

    return blurred

def step2_3(img):# 计算梯度，并给出要求图像
    ix = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    iy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    ix2 = ix ** 2
    iy2 = iy ** 2
    ixiy = ix * iy

    return ix2, iy2, ixiy

def step4(ix2, iy2, ixiy, sigma):# 再次滤波
    ix2_blurred = cv2.GaussianBlur(ix2, (3, 3), sigma)
    iy2_blurred = cv2.GaussianBlur(iy2, (3, 3), sigma)
    ixiy_blurred = cv2.GaussianBlur(ixiy, (3, 3), sigma)

    return ix2_blurred, iy2_blurred, ixiy_blurred

def step5_6(ix2, iy2, ixiy, k):# 计算矩阵，计算Harris响应函数
    det_m = (ix2 * iy2) - (ixiy ** 2)
    trace_m = ix2 + iy2
    R = det_m - k * (trace_m ** 2)

    return R

def step7(R):# 阈值处理
    threshold = 0.01 * R.max()
    R[R < threshold] = 0
    R[R >= threshold] = 255

    return R

def step8(R):# 非极大值抑制(NMS)
    nms = np.zeros_like(R, dtype=np.float64)

    for y in range(1, R.shape[0] - 1):
        for x in range(1, R.shape[1] - 1):
            if R[y, x] == 0:
                continue

            # 获取当前像素的邻域
            neighborhood = R[y - 1:y + 2, x - 1:x + 2]

            # 如果当前像素是邻域中的最大值，则保留，否则置为0
            if R[y, x] == np.max(neighborhood):
                nms[y, x] = R[y, x]

    return nms

def step9(nms, original_img):# 绘制角点
    # 获取角点的坐标
    corners = np.argwhere(nms > 0)
    result = original_img.copy()

    for y, x in corners:
        cv2.circle(result, (int(x), int(y)), 3, (0, 0, 255), -1)

    return result

if __name__ == "__main__":
    img_path = input("请输入图像路径：")
    sigma1 = float(input("请输入第一次高斯滤波的sigma值："))
    sigma2 = float(input("请输入第二次高斯滤波的sigma值："))

    img = cv2.imread(img_path)

    blurred_img = step1(img_path, sigma1)
    ix2, iy2, ixiy = step2_3(blurred_img)
    ix2, iy2, ixiy = step4(ix2, iy2, ixiy, sigma2)
    R = step5_6(ix2, iy2, ixiy, 0.04)
    R = step7(R)
    nms = step8(R)
    result = step9(nms, img)

    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.savefig("./hw3-cv2-刘奇玮/Harris.png", dpi=300, bbox_inches="tight")
    plt.show()

