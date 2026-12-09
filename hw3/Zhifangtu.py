import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
img=np.array(Image.open('input.jpg').convert('L'))
print(img.shape,img.dtype)
#读图
N=img.size
hist=np.zeros(256,dtype=np.int64)
for i in img.ravel():
    hist[i]+=1
cur=0
#统计灰度直方图
cdf=np.zeros(256,dtype=np.double)
for i in range(256):
    cur+=hist[i]
    cdf[i]=cur/N
    #print(cur," ",hist[i]," ",cdf[i])
#前缀和
lut=np.zeros(256,dtype=np.uint8)
for i in range(256):
    lut[i]=round(255*cdf[i])
out=lut[img]
Image.fromarray(out).save("out.jpg")
#输出
print("N=", N)
print("cdf[255]=", cdf[255])
print("max:",out.max())
print("min:",out.min())
#可视化：原图，均衡化后，前后直方图
fig, ax = plt.subplots(2, 2, figsize=(10, 8))
ax[0][0].imshow(img, cmap='gray', vmin=0, vmax=255); ax[0][0].set_title('input')
ax[0][1].imshow(out, cmap='gray', vmin=0, vmax=255); ax[0][1].set_title('equalized')
ax[1][0].hist(img.ravel(), bins=256, range=(0, 256), color='black')
ax[1][0].set_title('hist before')
ax[1][1].hist(out.ravel(), bins=256, range=(0, 256), color='black')
ax[1][1].set_title('hist after')
for a in (ax[0][0], ax[0][1]):
    a.axis('off')
plt.tight_layout()
plt.savefig('zhifangtu.png', dpi=120)
plt.show()