# 导入库
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
# 筛选角点的辅助函数
def harris(gray,window):
    # 还是先算梯度
    blurred=cv2.GaussianBlur(gray.astype(float),(3,3),0.8)
    gx=cv2.Sobel(blurred,cv2.CV_64F,1,0,ksize=3)
    gy=cv2.Sobel(blurred,cv2.CV_64F,0,1,ksize=3)
    sxx=cv2.GaussianBlur(gx*gx,(window,window),0)
    syy=cv2.GaussianBlur(gy*gy,(window,window),0)
    sxy=cv2.GaussianBlur(gx*gy,(window,window),0)
    # 设定k值并计算R值
    k=0.04
    response=sxx*syy-sxy**2-k*(sxx+syy)**2
    # 筛选足够强的response。他应该满足大于阈值且99范围内最大
    maximum=cv2.dilate(response,np.ones((9,9),dtype=np.uint8))
    corners=(response>0.05*response.max())&(response>0)
    corners&=response==maximum
    # 最外围的点舍去
    corners[:4,:]=False
    corners[-4:,:]=False
    corners[:,:4]=False
    corners[:,-4:]=False
    return response,corners
# 转灰度图。
folder=Path(__file__).parent
image=cv2.imread(str(folder.parent/"input.jpg"))
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
# 分别设置三种窗口值来比较
windows=[3,7,15]
# 窗口更小更容易受细节影响， 

fig,axes=plt.subplots(2,3,figsize=(15,8))
for index,window in enumerate(windows):
    response,corners=harris(gray,window)
    # 用红圈标记角点
    rows,cols=np.where(corners)
    marked=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    for row,col in zip(rows,cols):
        cv2.circle(marked,(int(col),int(row)),4,(255,30,30),2)
   #对数变换来压缩差异，让更小的reponse也能看清，然后做一个热力图
    axes[0,index].imshow(np.log1p(np.maximum(response,0)),cmap="hot")
    axes[0,index].set_title(f"Positive R (log), window={window}")
    axes[1,index].imshow(marked)
    axes[1,index].set_title(f"Window {window}, {len(rows)} corners")
    print(f"Harris 窗口 {window}×{window}，检测到 {len(rows)} 个角点")
# 隐藏坐标轴并保存窗口对比图。
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
fig.savefig(folder/"harris.png",dpi=150)
plt.close(fig)
