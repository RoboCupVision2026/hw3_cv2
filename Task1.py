import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

img_path=input("请输入想处理的图片的路径：")
img=cv2.imread(img_path)
if img is None:
    raise FileNotFoundError("图片读取失败，请检查路径是否正确")
img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
ksize,ksigma=input("请根据输入图片情况设置高斯滤波核的size和sigma，空格隔开：").split()
n=int(input("请根据图片情况输入合适的Sobel核大小（奇数）："))

img_blur=cv2.GaussianBlur(img_gray,(int(ksize),int(ksize)),sigmaX=float(ksigma))
img_padded=np.pad(img_blur,(((n-1)//2,(n-1)//2),((n-1)//2,(n-1)//2)),mode="edge")

def mksobelkernel(size):
    if size<3 or size%2==0:
        raise ValueError("输入Sobel核大小不合法")
    smooth=np.array([math.comb(size-1,i) for i in range(size)],dtype=np.float32)
    base=np.array([-1,0,1],dtype=np.float32)
    if(size)==3:
        derivative=base
    else:
        coefficients=np.array([math.comb(size-3,i) for i in range(size-2)],dtype=np.float32)
        derivative=np.convolve(coefficients,base)
    kx=np.outer(smooth,derivative)
    ky=kx.T
    return kx,ky
kernel_x,kernel_y=mksobelkernel(n)

h,w=img_gray.shape
Gx=np.zeros((h,w),dtype=np.float32)
Gy=np.zeros((h,w),dtype=np.float32)

for i in range(h):
    for j in range(w):
        Gx[i,j]=np.sum(img_padded[i:i+n,j:j+n]*kernel_x)
        Gy[i,j]=np.sum(img_padded[i:i+n,j:j+n]*kernel_y)
G=np.sqrt(Gx**2+Gy**2)
Gx=np.abs(Gx)
Gy=np.abs(Gy)

plt.figure(figsize=(12,9))
gx_limit=np.percentile(np.abs(Gx),99)
gy_limit=np.percentile(np.abs(Gy),99)
g_limit=np.percentile(G,99)

plt.subplot(2,2,1)
plt.imshow(img_gray,cmap="gray")
plt.title("原始灰度图像")
plt.axis("off")

if g_limit>0:
    G_norm=np.clip(G/g_limit,0,1)
else:
    G_nome=np.zeros_like(G)
gamma=0.5
G_disp=G_norm**gamma
plt.subplot(2,2,2)
plt.imshow(G_disp,cmap="gray",vmin=0,vmax=1)
plt.title("经过优化的梯度幅值图")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(Gx,cmap="gray",vmin=0,vmax=gx_limit)
plt.title("X方向梯度图")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(Gy,cmap="gray",vmin=0,vmax=gy_limit)
plt.title("Y方向梯度图")
plt.axis("off")

plt.tight_layout()
plt.show()