import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("hw2_task1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

def harris_manual(gray, k=0.04, threshold=0.01, block_size=3):
    Ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    
    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy
    
    kernel = np.ones((block_size, block_size)) / (block_size**2)
    Sxx = cv2.filter2D(Ixx, -1, kernel)
    Syy = cv2.filter2D(Iyy, -1, kernel)
    Sxy = cv2.filter2D(Ixy, -1, kernel)
    
    det = Sxx * Syy - Sxy** 2
    trace = Sxx + Syy
    R = det - k * trace**2
    R_norm = R / R.max()
    corners = (R_norm > threshold).astype(np.uint8)
    
    h, w = corners.shape
    out = np.zeros_like(corners)
    for i in range(1, h-1):
        for j in range(1, w-1):
            if corners[i,j] and R[i,j] == R[i-1:i+2, j-1:j+2].max():
                out[i,j] = 1
    return Ixx, Iyy, Ixy, R_norm, out
Ixx, Iyy, Ixy, R, corners = harris_manual(gray)

vis = cv2.cvtColor((gray*255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
ys, xs = np.where(corners == 1)
for y, x in zip(ys, xs):
    cv2.circle(vis, (x, y), 3, (255,0,0), -1)
    
plt.figure(figsize=(12,4))
plt.subplot(1,4,1); 
plt.imshow(Ixx, cmap='gray'); 
plt.title('Ix^2'); 
plt.axis('off')
plt.subplot(1,4,2); 
plt.imshow(Iyy, cmap='gray'); 
plt.title('Iy^2'); 
plt.axis('off')
plt.subplot(1,4,3); 
plt.imshow(Ixy, cmap='gray'); 
plt.title('IxIy'); 
plt.axis('off')
plt.subplot(1,4,4); 
plt.imshow(vis); 
plt.title('Harris Corners'); 
plt.axis('off')

plt.savefig('hw2_task3.jpg')
plt.show()