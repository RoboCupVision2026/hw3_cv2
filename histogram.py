import cv2
import numpy as np
import matplotlib.pyplot as plt


def calculate_histogram(image):
    histogram = np.zeros(256, dtype=np.int64)

    # 统计每个灰度值出现的次数
    for pixel in image.ravel():
        histogram[pixel] += 1

    return histogram


def manual_histogram_equalization(image):
    histogram = calculate_histogram(image)

    cdf = np.zeros(256)
    cumulative = 0

    for gray in range(256):
        cumulative += histogram[gray]
        cdf[gray] = cumulative / image.size

    mapping = np.floor(cdf * 255 + 0.5).astype(np.uint8) #向下整

    equalized = mapping[image]

    return equalized, histogram


if __name__ == "__main__":
    image = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

    equalized, original_histogram = manual_histogram_equalization(image)
    equalized_histogram = calculate_histogram(equalized)

    cv2.imwrite("equalized.png", equalized)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    axes[0,0].imshow(image, cmap='gray', vmin=0, vmax=255)
    axes[0,0].set_title('Original')
    axes[0,0].axis('off')

    axes[0,1].imshow(equalized, cmap='gray', vmin=0, vmax=255)
    axes[0,1].set_title('Histogram equalization')
    axes[0,1].axis('off')

    axes[1,0].bar(range(256), original_histogram, width=1, color='gray')
    axes[1,0].set_title('Original histogram')
    axes[1,0].set_xlabel('Gray level')
    axes[1,0].set_ylabel('Pixel count')
    axes[1,0].set_xlim(-0.5, 255.5)

    axes[1,1].bar(range(256), equalized_histogram, width=1, color='gray')
    axes[1,1].set_title('Equalized histogram')
    axes[1,1].set_xlabel('Gray level')
    axes[1,1].set_ylabel('Pixel count')
    axes[1,1].set_xlim(-0.5, 255.5)

    plt.tight_layout()
    plt.savefig("histogram_comparison.png", dpi=150)
    plt.show()