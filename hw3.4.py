import cv2
import numpy as np
import matplotlib.pyplot as plt
def manual_hist_equalize(image):
    hist = cv2.calcHist([image], [0], None, [256], [0, 256])
    total_pixels = image.size
    pdf = hist. ravel() / total_pixels
    cdf = pdf.cumsum()
    cdf_normalized = (cdf * 255).astype(np.uint8)
    equalized_image = cdf_normalized[image]
    return equalized_image, hist.ravel()
img = cv2.imread('2.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Error: Could not read the image.")
else:
    equalized_img, original_hist = manual_hist_equalize(img)
    equalized_hist = cv2.calcHist([equalized_img], [0], None, [256], [0, 256]).ravel()
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('1. Original Image')
    plt.axis('off')
    plt.subplot(2, 2, 2)
    plt.plot(original_hist, color='blue')
    plt.title('2. Original Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.subplot(2, 2, 3)
    plt.imshow(equalized_img, cmap='gray')
    plt.title('3. Equalized Image')
    plt.axis('off')
    plt.subplot(2, 2, 4)
    plt.plot(equalized_hist, color='red')
    plt.title('4. Equalized Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')

    plt.tight_layout()
    plt.savefig('t4_result.png', dpi=150)
    plt.show()