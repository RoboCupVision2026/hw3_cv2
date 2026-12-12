import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("hw2_task1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

def canny_manual(gray, sigma=1.0, low=0.1, high=0.2):
    blur = cv2.GaussianBlur(gray, (5, 5), sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.degrees(np.arctan2(gy, gx))
    angle = (angle + 180) % 180
    
    h, w = mag.shape
    nms = np.zeros_like(mag)
    for i in range(1, h-1):
        for j in range(1, w-1):
            a = angle[i, j]
            neighbors = []
            if (0 <= a < 22.5) or (157.5 <= a < 180):
                neighbors = [mag[i, j-1], mag[i, j+1]]
            elif 22.5 <= a < 67.5:
                neighbors = [mag[i-1, j+1], mag[i+1, j-1]]
            elif 67.5 <= a < 112.5:
                neighbors = [mag[i-1, j], mag[i+1, j]]
            else:
                neighbors = [mag[i-1, j-1], mag[i+1, j+1]]
            if mag[i, j] >= max(neighbors):
                nms[i, j] = mag[i, j]
                
    strong = nms > high
    weak = (nms >= low) & (nms <= high)
    edge = np.zeros_like(nms, dtype=np.uint8)
    edge[strong] = 255
    
    for i in range(1, h-1):
        for j in range(1, w-1):
            if weak[i, j] and np.any(edge[i-1:i+2, j-1:j+2] == 255):
                edge[i, j] = 255
                
    return mag, nms, edge

mag, nms, edge = canny_manual(gray)
plt.figure(figsize=(12, 4))
plt.subplot(1,3,1); 
plt.imshow(mag, cmap='gray'); 
plt.title('Gradient'); 
plt.axis('off')
plt.subplot(1,3,2); 
plt.imshow(nms, cmap='gray'); 
plt.title('NMS'); 
plt.axis('off')
plt.subplot(1,3,3); 
plt.imshow(edge, cmap='gray'); 
plt.title('Canny Edge'); 
plt.axis('off')

plt.savefig('hw2_task2.jpg')
plt.show()







