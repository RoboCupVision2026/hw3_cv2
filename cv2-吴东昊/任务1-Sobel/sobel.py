from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(float)
k=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=float)
gx=cv2.filter2D(gray,-1,k)
gy=cv2.filter2D(gray,-1,k.T)
mag=np.hypot(gx,gy)
fig,ax=plt.subplots(2,2,figsize=(8,10))
pics=[gray,np.abs(gx),np.abs(gy),mag]
names=['Original','Sobel x','Sobel y','Magnitude']
for a,b,name in zip(ax.flat,pics,names):
    a.imshow(b,cmap='gray')
    a.set_title(name)
    a.axis('off')
plt.tight_layout()
plt.savefig(p/'sobel.png',dpi=150)
plt.close()
