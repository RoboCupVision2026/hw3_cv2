from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
# 非极大值抑制
def nms(mag,angle):
    h,w=mag.shape
    out=np.zeros((h,w))
    for i in range(1,h-1):
        for j in range(1,w-1):
            d=angle[i,j]
            if d<22.5 or d>=157.5:
                a,b=mag[i,j-1],mag[i,j+1]
            elif d<67.5:
                a,b=mag[i-1,j-1],mag[i+1,j+1]
            elif d<112.5:
                a,b=mag[i-1,j],mag[i+1,j]
            else:
                a,b=mag[i-1,j+1],mag[i+1,j-1]
            if mag[i,j]>a and mag[i,j]>=b:
                out[i,j]=mag[i,j]
    return out
# 边缘连接
def link(a,low,high):
    h,w=a.shape
    out=(a>=high).astype(np.uint8)*255
    todo=list(zip(*np.where(out==255)))
    while todo:
        y,x=todo.pop()
        for i in range(max(0,y-1),min(h,y+2)):
            for j in range(max(0,x-1),min(w,x+2)):
                if a[i,j]>=low and out[i,j]==0:
                    out[i,j]=255
                    todo.append((i,j))
    return out
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
blur=cv2.GaussianBlur(gray.astype(float),(5,5),1.2)
gx=cv2.Sobel(blur,cv2.CV_64F,1,0,ksize=3)
gy=cv2.Sobel(blur,cv2.CV_64F,0,1,ksize=3)
mag=np.hypot(gx,gy)
angle=np.degrees(np.arctan2(gy,gx))%180
thin=nms(mag,angle)
low,high=50,120
edges=link(thin,low,high)
cls=np.zeros_like(gray)
cls[thin>=low]=100
cls[thin>=high]=255
fig,ax=plt.subplots(2,3,figsize=(10,10))
pics=[gray,blur,mag,thin,cls,edges]
names=['Original','Gaussian','Gradient','NMS',f'Threshold {low}/{high}','Edge linking']
for a,b,name in zip(ax.flat,pics,names):
    a.imshow(b,cmap='gray',vmin=0,vmax=max(1,b.max()))
    a.set_title(name)
    a.axis('off')
plt.tight_layout()
plt.savefig(p/'canny.png',dpi=150)
plt.close()
