import cv2
import numpy as np
import matplotlib.pyplot as plt

img_path=input("请输入想处理的图片的路径：")
img=cv2.imread(img_path)
if img is None:
    raise FileNotFoundError("图片读取失败，请检查路径是否正确")
img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
h,w=img_gray.shape
total=h*w

origin=np.zeros(256,dtype=np.int64)
for i in range(h):
    for j in range(w):
        origin[img_gray[i,j]]+=1

cdf=np.cumsum(origin)

cdf_min=cdf[cdf>0].min()
if total==cdf_min:
    fx=np.arange(256,dtype=np.uint8)
else:
    fx=np.round((cdf-cdf_min)/(total-cdf_min)*255)
fx=np.clip(fx,0,255).astype(np.uint8)

img_equalized=fx[img_gray]
new=np.zeros(256,dtype=np.int64)
for i in range(h):
    for j in range(w):
        new[img_equalized[i,j]]+=1

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(img_gray,cmap="gray",vmin=0,vmax=255)
plt.title("原始灰度图像")
plt.axis("off")

plt.subplot(2,2,2)
plt.bar(range(256),origin,width=1)
plt.title("原始灰度直方图")
plt.xlim(0,255)

plt.subplot(2,2,3)
plt.imshow(img_equalized,cmap="gray",vmin=0,vmax=255)
plt.title("均衡化后的灰度图像")
plt.axis("off")

plt.subplot(2,2,4)
plt.bar(range(256),new,width=1)
plt.title("均衡化后的灰度直方图")
plt.xlim(0,255)

plt.tight_layout()
plt.show()