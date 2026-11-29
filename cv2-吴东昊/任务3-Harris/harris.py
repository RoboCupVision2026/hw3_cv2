from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
def harris(gray,n):
    blur=cv2.GaussianBlur(gray.astype(float),(5,5),1)
    gx=cv2.Sobel(blur,cv2.CV_64F,1,0,ksize=3)
    gy=cv2.Sobel(blur,cv2.CV_64F,0,1,ksize=3)
    a=cv2.GaussianBlur(gx*gx,(n,n),2)
    b=cv2.GaussianBlur(gx*gy,(n,n),2)
    c=cv2.GaussianBlur(gy*gy,(n,n),2)
    r=a*c-b*b-0.04*(a+c)**2
    # 非极大值抑制
    mask=(r>0.01*r.max())&(r==cv2.dilate(r,np.ones((5,5),np.uint8)))
    points=np.argwhere(mask)
    return r,points
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
case=[3,7,15]
res=[harris(gray,n) for n in case]
top=max(r.max() for r,points in res)
fig,ax=plt.subplots(2,3,figsize=(10,10))
for i,(r,points) in enumerate(res):
    out=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    for y,x in points:
        cv2.circle(out,(int(x),int(y)),3,(255,0,0),1)
    ax[0,i].imshow(r,cmap='hot',vmin=0,vmax=top)
    ax[0,i].set_title(f'R, window={case[i]}')
    ax[1,i].imshow(out)
    ax[1,i].set_title(f'Corners: {len(points)}')
    print(case[i],len(points))
for a in ax.flat:
    a.axis('off')
plt.tight_layout()
plt.savefig(p/'harris对比.png',dpi=150)
plt.close()
