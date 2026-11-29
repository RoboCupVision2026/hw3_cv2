import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('2.jpg')
if img is None:
    print("Error: Could not read the image.")
else:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    nms = np.where(grad_magnitude == cv2.dilate(grad_magnitude, None), grad_magnitude, 0)
    nms_binary = np.where(nms > 0, 255, 0).astype(np.uint8)
    edges = cv2.Canny(blurred, 50, 100)
    plt.figure(figsize=(10, 10))


    plt.subplot(1, 3, 1)
    plt.imshow(grad_magnitude, cmap='gray')
    plt.title('1. Gradient Magnitude')
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(nms_binary, cmap='gray', vmin=0, vmax=255)
    plt.title('2. NMS')
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.imshow(edges, cmap='gray') 
    plt.title('3. Edges')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('t2_result.jpg', dpi=150)
    plt.show()