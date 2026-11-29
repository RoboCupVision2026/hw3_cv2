import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage


def sobel_filter(image):
    image = image.astype(np.float32)

    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    grad_x = ndimage.convolve(image, sobel_x)
    grad_y = ndimage.convolve(image, sobel_y)
   
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    return grad_x, grad_y, magnitude


if __name__ == "__main__":
    image = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
    grad_x, grad_y, magnitude = sobel_filter(image)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    axes[0,0].imshow(image, cmap='gray', vmin=0, vmax=255)
    axes[0,0].set_title('Original')
    axes[0,0].axis('off')

    axes[0,1].imshow(np.abs(grad_x), cmap='gray')
    axes[0,1].set_title('Sobel X: absolute value')
    axes[0,1].axis('off')

    axes[1,0].imshow(np.abs(grad_y), cmap='gray')
    axes[1,0].set_title('Sobel Y: absolute value')
    axes[1,0].axis('off')

    axes[1,1].imshow(magnitude, cmap='gray')
    axes[1,1].set_title('Gradient magnitude')
    axes[1,1].axis('off')

    plt.tight_layout()
    plt.savefig("sobol_result.png", dpi=150)
    plt.show()