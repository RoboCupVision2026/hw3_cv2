import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
img=cv2.imread('input.jpg',cv2.IMREAD_GRAYSCALE)
#读入
Gx=cv2.Sobel(img,cv2.CV_64F,1,0,ksize=3)
Gy=cv2.Sobel(img,cv2.CV_64F,0,1,ksize=3)
#x,y,方向上求偏导
mag=np.sqrt(Gx**2+Gy**2)
fig,ax=plt.subplots(2,2,figsize=(8,8))
ax[0][0].imshow(img, cmap="gray")
ax[0][0].set_title("input")
ax[0][1].imshow(np.abs(Gx), cmap="gray")
ax[0][1].set_title("|Ix|")
ax[1][0].imshow(np.abs(Gy), cmap="gray")
ax[1][0].set_title("|Iy|")
ax[1][1].imshow(mag, cmap="gray")
ax[1][1].set_title("mag")
#画出可视化结果
plt.tight_layout()
plt.savefig('sobelOutput.png',dpi=120)
plt.show()