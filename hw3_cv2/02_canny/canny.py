# 导入路径、图像处理、数组计算和绘图库。
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
#非最大值抑制的辅助函数
def non_maximum_suppression(magnitude,angle):
    # 创建全零数组
    height,width=magnitude.shape
    thin=np.zeros_like(magnitude)
    # 计算出梯度后把角度量化，然后在该方向上比较相邻的梯度
    for row in range(1,height-1):
        for col in range(1,width-1):
            direction=angle[row,col]
            if direction<22.5 or direction>=157.5:
                first=magnitude[row,col-1]
                second=magnitude[row,col+1]
            elif direction<67.5:
                first=magnitude[row-1,col-1]
                second=magnitude[row+1,col+1]
            elif direction<112.5:
                first=magnitude[row-1,col]
                second=magnitude[row+1,col]
            else:
                first=magnitude[row-1,col+1]
                second=magnitude[row+1,col-1]
            # 比较幅值保留相邻大的
            value=magnitude[row,col]
            if value>first and value>=second:
                thin[row,col]=value
    return thin
# 双阈值分类和边缘连接的辅助函数。
def connect_edges(thin,low,high):
    # 用两个阈值划分强边缘和弱边缘。
    strong=thin>=high
    weak=(thin>=low)&(thin<high)
    # 保留强边缘
    edges=strong.astype(np.uint8)*255
    stack=np.argwhere(strong).tolist()
    height,width=thin.shape
    # 新连接上的弱边缘也继续参与搜索，保留整条连通的弱边缘链。
    while stack:
        row,col=stack.pop()
        for y in range(max(0,row-1),min(height,row+2)):
            for x in range(max(0,col-1),min(width,col+2)):
                if weak[y,x] and edges[y,x]==0:
                    edges[y,x]=255
                    stack.append((y,x))
    return edges,strong,weak



#下面是主函数
folder=Path(__file__).parent
image=cv2.imread(str(folder.parent/"input.jpg"))
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) #先变成灰度图
# 1 高斯，减小噪声
blurred=cv2.GaussianBlur(gray.astype(float),(5,5),1.2)
# 2. 计算梯度，能体现该点范围内亮度变化趋势
gx=cv2.Sobel(blurred,cv2.CV_64F,1,0,ksize=3)
gy=cv2.Sobel(blurred,cv2.CV_64F,0,1,ksize=3)
magnitude=np.sqrt(gx**2+gy**2)
angle=np.degrees(np.arctan2(gy,gx))%180
# 3. 非极大值抑制。把边缘变细
thin=non_maximum_suppression(magnitude,angle)
# 4、5. 双阈值分类，再连接强边缘及与它连通的弱边缘。
low,high=50,120
edges,strong,weak=connect_edges(thin,low,high)


#做了一张强弱边缘展示图 
classified=np.zeros(gray.shape,dtype=np.uint8)
classified[weak]=75
classified[strong]=255
#画图
fig,axes=plt.subplots(2,3,figsize=(15,8))
pictures=[gray,blurred,magnitude,thin,classified,edges]
titles=["Original gray","Gaussian blur","Gradient magnitude",
        "Non-maximum suppression",f"Thresholds {low}/{high}","Linked edges"]
limits=[255,255,max(magnitude.max(),1),max(magnitude.max(),1),255,255]
for ax,picture,title,limit in zip(axes.flat,pictures,titles,limits):
    ax.imshow(picture,cmap="gray",vmin=0,vmax=limit)
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
fig.savefig(folder/"canny.png",dpi=150)
plt.close(fig)
