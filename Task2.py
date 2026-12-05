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
value1,value2=input("请根据图片情况输入合适的双阈值上界在nms非零元中的分位数（百分号前的值）和下界与上界的比值：").split()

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
angle=np.degrees(np.arctan2(Gy,Gx))%180

def donms(G,angle):
    h,w=G.shape
    nms=np.zeros_like(G,dtype=np.float32)
    for i in range(1,h-1):
        for j in range(1,w-1):
            if angle[i,j]<22.5 or angle[i,j]>=157.5:
                if G[i,j]>=G[i,j-1] and G[i,j]>=G[i,j+1]:
                    nms[i,j]=G[i,j]
            elif angle[i,j]<67.5:
                if G[i,j]>=G[i-1,j-1] and G[i,j]>=G[i+1,j+1]:
                    nms[i,j]=G[i,j]
            elif angle[i,j]<112.5:
                if G[i,j]>=G[i-1,j] and G[i,j]>=G[i+1,j]:
                    nms[i,j]=G[i,j]
            else:
                if G[i,j]>=G[i-1,j+1] and G[i,j]>=G[i+1,j-1]:
                    nms[i,j]=G[i,j]
    return nms
nms=donms(G,angle)

def getlowhigh(nms,value1,value2):
    if not 0<=value1<=100:
        raise ValueError("分位数必须在0到100之间")
    if not 0<value2< 1:
        raise ValueError("低高阈值比例必须在0到1之间")
    nms_values=nms[nms>0]
    if len(nms_values)==0:
        return 1,2
    else:
        high=np.percentile(nms_values,value1)
        low=high*value2
        return low,high
low,high=getlowhigh(nms,int(value1),float(value2))
def choose(nms,low,high):
    if low<0 or high<=low:
        raise ValueError("阈值设置不合理")
    result=np.zeros_like(nms,dtype=np.uint8)
    strong=nms>=high
    weak=(nms>=low)&(nms<high)
    result[strong]=2
    result[weak]=1
    return result
result=choose(nms,low,high)
def chooseedge(result,nms):
    h,w=result.shape
    result_padded=np.pad(result,((1,1),(1,1)),mode="constant",constant_values=0)
    changed=True
    while changed:
        changed=False
        for i in range(1,h+1):
            for j in range(1,w+1):
                if result_padded[i,j]==1:
                    if np.any(result_padded[i-1:i+2,j-1:j+2]==2):
                        result_padded[i,j]=2
                        changed=True
    result_final=(result_padded[1:-1,1:-1]==2).astype(np.uint8)*nms
    return result_final
img_edge=chooseedge(result,nms)

plt.figure(figsize=(15,10))

plt.subplot(2,3,1)
plt.imshow(img_gray,cmap="gray")
plt.title("原始灰度图像")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(img_blur,cmap="gray")
plt.title(f"高斯滤波结果(size={ksize},sigma={ksigma})")
plt.axis("off")

def mkbetter(matrix,gamma,percent,brightness=1.0):
    matrix_limit=np.percentile(matrix,percent)
    if matrix_limit>0:
        matrix_norm=np.clip(matrix/matrix_limit,0,1)
    else:
        matrix_norm=np.zeros_like(matrix)
    return matrix_norm**gamma*brightness

gamma1=0.5
plt.subplot(2,3,3)
#plt.imshow(mkbetter(G,gamma1,99),cmap="gray",vmin=0,vmax=1)
plt.imshow(G,cmap="gray")
#plt.title(f"优化后的梯度幅值图(gamma={gamma1})")
plt.title("梯度幅值图")
plt.axis("off")

gamma2=1
plt.subplot(2,3,4)
#plt.imshow(mkbetter(nms,gamma2,98,2),cmap="gray",vmin=0,vmax=1)
plt.imshow(nms,cmap="gray")
#plt.title(f"优化后的NMS结果图(gamma={gamma2})")
plt.title("NMS结果图")
plt.axis("off")

result_show=np.zeros((*result.shape,3),dtype=np.uint8)
result_show[result==1]=[0,0,255]
result_show[result==2]=[255,0,0]
plt.subplot(2,3,5)
plt.imshow(result_show)
plt.title("双阈值处理结果(蓝色表示弱边缘，红色表示强边缘)")
plt.axis("off")

gamma3=1
plt.subplot(2,3,6)
#plt.imshow(mkbetter(img_edge,gamma3,98,2),cmap="gray",vmin=0,vmax=1)
plt.imshow(img_edge,cmap="gray")
#plt.title(f"优化后的双阈值结果图(gamma={gamma3})")
plt.title("边缘检测结果图")
plt.axis("off")

plt.tight_layout()
plt.show()