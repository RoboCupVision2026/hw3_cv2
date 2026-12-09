import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
img=cv2.imread("input.jpg",cv2.IMREAD_GRAYSCALE)
img=cv2.GaussianBlur(img,(5,5),1.4)
#读入后先做一遍高斯滤波
gx=cv2.Sobel(img,cv2.CV_64F,1,0,ksize=3)
gy=cv2.Sobel(img,cv2.CV_64F,0,1,ksize=3)
mag=np.hypot(gx,gy)
mag=mag/mag.max()*255
#拉伸一下梯度
ang=np.degrees(np.arctan2(gy,gx))%180

#1.非极大值抑制。
m=np.pad(mag,1)
d0=(ang<22.5)|(ang>=157.5)
d45=(ang>=22.5)&(ang<67.5)
d90=(ang>=67.5)&(ang<112.5)
d135 = (ang >= 112.5) & (ang < 157.5)
keep = ((d0&(mag>m[1:-1,:-2])&(mag>m[1:-1,2:]))|(d45&(mag>m[:-2,2:])&(mag>m[2:, :-2]))|
        (d90&(mag>m[:-2,1:-1])&(mag>m[2:,1:-1]))|
        (d135&(mag>m[2:,:-2])&(mag>m[:-2,2:])))
#局部最大

#2.双阈值
nms = np.where(keep, mag, 0)
low,high=20,60
strong=nms>=high
weak=(nms>low)&(~strong)
n,lab=cv2.connectedComponents((strong|weak).astype(np.uint8),connectivity=8)
edges=np.isin(lab,np.unique(lab[strong]))&(lab>0)
#3.输出，分步
fig,ax=plt.subplots(2,2,figsize=(10,10))
ax[0][0].imshow(img,cmap='gray'); ax[0][0].set_title('input')
ax[0][1].imshow(mag,cmap='gray'); ax[0][1].set_title('gradient')
ax[1][0].imshow(nms,cmap='gray'); ax[1][0].set_title('NMS')
ax[1][1].imshow(edges,cmap='gray'); ax[1][1].set_title('result')
for a in ax.ravel():
    a.axis('off')
plt.tight_layout()
plt.savefig('canny.png', dpi=120)
plt.show()