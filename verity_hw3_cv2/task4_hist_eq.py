import cv2
import numpy as np
import matplotlib.pyplot as plt

def manual_hist_equalization(image_path):
    # 1. 读取图像 (必须为灰度图)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("图片读取失败")
        return

    # 2. 计算原始直方图
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])
    
    # 3. 计算累积分布函数 (CDF)
    cdf = hist.cumsum()
    # 归一化 CDF 到 0-255 之间
    cdf_normalized = cdf * float(hist.max()) / cdf.max()
    
    # 4. 根据 CDF 进行像素映射 (手动均衡化)
    # 创建映射表
    cdf_m = np.ma.masked_equal(cdf, 0) # 去除 0 元素避免除以 0
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf = np.ma.filled(cdf_m, 0).astype('uint8')
    
    # 映射原图
    img_eq = cdf[img]
    
    # 5. 可视化
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1), plt.imshow(img, cmap='gray'), plt.title('Original Image')
    plt.subplot(2, 2, 2), plt.plot(hist, color='black'), plt.title('Original Histogram')
    
    plt.subplot(2, 2, 3), plt.imshow(img_eq, cmap='gray'), plt.title('Equalized Image')
    # 计算均衡化后的直方图
    hist_eq, _ = np.histogram(img_eq.flatten(), 256, [0, 256])
    plt.subplot(2, 2, 4), plt.plot(hist_eq, color='black'), plt.title('Equalized Histogram')
    
    plt.tight_layout()
    plt.savefig('images/task4_hist_eq_result.png')
    plt.show()

if __name__ == '__main__':
    manual_hist_equalization('images/lena.jpg')
