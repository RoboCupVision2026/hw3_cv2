# 导入
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
# 统计灰度分布频度
def equalize(gray):
    histogram=np.zeros(256,dtype=np.int64)
    for value in gray.flat:
        histogram[value]+=1
    cumulative=np.cumsum(histogram)
    first_count=cumulative[histogram>0][0]
    if first_count==gray.size:
        return gray.copy()
    # 映射 
    mapping=(cumulative-first_count)*255/(gray.size-first_count)
    mapping=np.round(mapping).clip(0,255).astype(np.uint8)
    return mapping[gray]
# 转灰度图
folder=Path(__file__).parent
image=cv2.imread(str(folder.parent/"input.jpg"))
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
# 压缩灰度范围，得到用于实验的低对比度输入。
low_contrast=(80+gray.astype(float)*0.35).astype(np.uint8)
result=equalize(low_contrast)
# 画图
fig,axes=plt.subplots(2,2,figsize=(12,8))
pictures=[low_contrast,result]
titles=["Low-contrast input","Equalized result"]
for col,(picture,title) in enumerate(zip(pictures,titles)):
    axes[0,col].imshow(picture,cmap="gray",vmin=0,vmax=255)
    axes[0,col].set_title(title)
    axes[0,col].axis("off")
    axes[1,col].hist(picture.ravel(),bins=256,range=(0,256),color="steelblue")
    axes[1,col].set(xlim=(0,255),xlabel="Gray level",ylabel="Pixel count")
    axes[1,col].set_title("Histogram before" if col==0 else "Histogram after")
# 保存最终汇总图。
fig.tight_layout()
fig.savefig(folder/"histogram.png",dpi=150)
plt.close(fig)
