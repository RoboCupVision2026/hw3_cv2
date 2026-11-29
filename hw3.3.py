import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('2.jpg')
if img is None:
    print("Error: Could not read the image.")
else:  
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, 2, 3, 0.04)
    dst = cv2.dilate(dst, None)
    img[dst > 0.01 * dst.max()] = [0, 0, 255]
    img_with_corners = img.copy()
    for y, x in np.argwhere(dst > 0.01 * dst.max()):
        cv2.circle(img_with_corners, (x, y), 8, (0, 0, 255), 1)
    plt.figure(figsize=(10, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img_with_corners, cv2.COLOR_BGR2RGB))
    plt.title('Harris Corner Detection')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    dst_positive = np.where(dst > 0, dst, 0)  # Set negative values to zero for better visualization
    dst_log = np.log1p(dst_positive)  # Use log scale for better visualization
    plt.imshow(dst_log, cmap='gray', vmin=0, vmax=dst_log.max())
    plt.title('Corner Response')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('harris_corners.png',dpi=150)
    plt.show()