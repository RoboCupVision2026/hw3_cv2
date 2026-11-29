from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
def equalize(img):
    h=np.zeros(256,dtype=int)
    for v in img.flat:
        h[v]+=1
    base=h[h>0][0]
    if base==img.size:
        return img.copy(),h
    lut=np.zeros(256,dtype=np.uint8)
    s=0
    # 累计分布
    for i in range(256):
        s+=h[i]
        lut[i]=round(max(0,s-base)/(img.size-base)*255)
    return lut[img],h
p=Path(__file__).parent
img=plt.imread(p/'input.jpg')
img=cv2.resize(img,(432,600),interpolation=cv2.INTER_AREA)
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
out,h=equalize(gray)
fig,ax=plt.subplots(2,2,figsize=(9,9))
ax[0,0].imshow(gray,cmap='gray',vmin=0,vmax=255)
ax[0,0].set_title('Original')
ax[0,1].imshow(out,cmap='gray',vmin=0,vmax=255)
ax[0,1].set_title('Equalized')
ax[0,0].axis('off')
ax[0,1].axis('off')
ax[1,0].bar(range(256),h,width=1)
ax[1,0].set_title('Before')
ax[1,1].hist(out.ravel(),bins=256,range=(0,256))
ax[1,1].set_title('After')
for a in ax[1]:
    a.set_xlim(0,255)
plt.tight_layout()
plt.savefig(p/'均衡化对比.png',dpi=150)
plt.close()
