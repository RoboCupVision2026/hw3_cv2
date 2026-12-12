import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("hw2_task1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

def hist_equalize_manual(gray):
    hist = np.bincount(gray.flatten().astype(np.uint8), minlength=256)
    cdf = hist.cumsum()
    cdf_norm = 255 * cdf / cdf[-1]
    lut = cdf_norm.astype(np.uint8)
    return lut[gray.astype(np.uint8)], hist, cdf_norm

eq, hist, cdf = hist_equalize_manual((gray*255).astype(np.uint8))

plt.figure(figsize=(10,4))
plt.subplot(1,2,1); 
plt.imshow(gray, cmap='gray'); 
plt.title('Original'); 
plt.axis('off')
plt.subplot(1,2,2); 
plt.imshow(eq, cmap='gray'); 
plt.title('Equalized'); 
plt.axis('off')
plt.savefig('hw2_task4_1')
plt.show()


plt.figure(figsize=(8,3))
plt.plot(hist, label='hist')
plt.plot(cdf, label='cdf')
plt.legend(); 
plt.title('Histogram & CDF'); 
plt.savefig('hw2_task4_2')
plt.show()