import cv2
import numpy as np
import matplotlib.pyplot as plt

def step1(path):  # 读取图像并计算灰度直方图
    # 以灰度模式读取图像；读取失败时明确报错
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # hist[k] 表示灰度级 k 在图像中出现的像素个数
    hist = np.bincount(img.ravel(), minlength=256)

    return img, hist


def step2(hist):  # 计算概率、累积分布函数和灰度映射
    total_pixels = hist.sum()  # 图像总像素数 N

    # 每个灰度级出现的概率 p_r(k) = n_k / N
    probability = hist / total_pixels

    # 累积分布 s_k = sum(p_r(i)), i 从 0 累加到 k
    cdf = np.cumsum(probability)

    # 将归一化累积分布映射到 0~255，并四舍五入为整数灰度级
    mapping = np.floor(cdf * 255 + 0.5).astype(np.uint8)

    return probability, cdf, mapping


def step3(img, mapping):  # 根据映射表生成均衡化图像
    # 用映射表将原图中每个像素的灰度级替换为新灰度级
    return mapping[img]


def main():
    # 输入待处理图像的路径
    img_path = input("请输入图像路径：").strip()

    # 步骤一：读取原图并统计灰度直方图
    original_img, original_hist = step1(img_path)

    # 步骤二：计算灰度概率、累积分布和变换映射 T(r)
    probability, cdf, mapping = step2(original_hist)

    # 步骤三：应用映射表，得到直方图均衡化后的图像
    equalized_img = step3(original_img, mapping)

    # 统计均衡化图像的灰度直方图
    equalized_hist = np.bincount(equalized_img.ravel(), minlength=256)

    # 左侧显示原图及其直方图，右侧显示均衡化结果及其直方图
    gray_levels = np.arange(256)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].imshow(original_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")
    axes[0, 1].bar(gray_levels, original_hist, width=1.0)
    axes[0, 1].set_title("Original Histogram")
    axes[0, 1].set_xlim(0, 255)

    axes[1, 0].imshow(equalized_img, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Histogram Equalized Image")
    axes[1, 0].axis("off")
    axes[1, 1].bar(gray_levels, equalized_hist, width=1.0)
    axes[1, 1].set_title("Equalized Histogram")
    axes[1, 1].set_xlim(0, 255)

    fig.tight_layout()
    plt.savefig("./hw3-cv2-刘奇玮/直方图均衡化.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
