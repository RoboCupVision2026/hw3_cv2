# 姓名：朱大为
import numpy as np
import cv2
import matplotlib.pyplot as plt


def sobel_filter(img, kernel):
    h, w = img.shape
    padded = np.pad(img, 1, mode="reflect")
    result = np.zeros((h, w), dtype=float)

    # 核的每个位置对应一张偏移后的图，按权重累加。
    for i in range(3):
        for j in range(3):
            result += kernel[i, j] * padded[i:i + h, j:j + w]
    return result


img = cv2.imread("original.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("无法读取 original.png")

kernel_x = np.array([[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]], dtype=float)
kernel_y = kernel_x.T

sobelx = sobel_filter(img, kernel_x)
sobely = sobel_filter(img, kernel_y)
magnitude = np.hypot(sobelx, sobely)

# 只调整显示范围，避免少数极亮的边缘掩盖细节。
limit = max(1, np.percentile(magnitude, 99))
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original")
axes[0, 1].imshow(np.abs(sobelx), cmap="gray", vmin=0, vmax=limit)
axes[0, 1].set_title("Sobel X |Gx|")
axes[1, 0].imshow(np.abs(sobely), cmap="gray", vmin=0, vmax=limit)
axes[1, 0].set_title("Sobel Y |Gy|")
axes[1, 1].imshow(magnitude, cmap="gray", vmin=0, vmax=limit)
axes[1, 1].set_title("Gradient magnitude")
for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("sobel_compare.png", dpi=150, bbox_inches='tight')
plt.show()
