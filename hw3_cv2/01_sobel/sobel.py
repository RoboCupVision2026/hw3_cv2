# 导入所需
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
# 变成灰度图
folder=Path(__file__).parent
image=cv2.imread(str(folder.parent/"input.jpg"))
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(float)
# 手动录入soble核
kernel=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=float)
gx=cv2.filter2D(gray,-1,kernel)
gy=cv2.filter2D(gray,-1,kernel.T)
# 把两个分量合成幅度
magnitude=np.sqrt(gx**2+gy**2)
# 把亮度变化显示出来
fig,axes=plt.subplots(2,2,figsize=(12,8))
pictures=[gray,np.abs(gx),np.abs(gy),magnitude]    #这里用绝对值因为只考虑变化成都不考虑具体数值
#画图
titles=["Original gray","Sobel |Gx|","Sobel |Gy|","Gradient magnitude"]
for ax,picture,title in zip(axes.flat,pictures,titles):
    ax.imshow(picture,cmap="gray")
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
fig.savefig(folder/"sobel.png",dpi=150)
