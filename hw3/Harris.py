import numpy as np
import matplotlib.pyplot as plt
import cv2
img=cv2.imread("input.jpg",cv2.IMREAD_GRAYSCALE)
fig,ax=plt.subplots(2,2,figsize=(10,10))
#读入，准备好子图
for a,block in zip(ax.ravel(),[2,5,9,15]):
    R=cv2.cornerHarris(np.float32(img),block,3,0.04)
    #调用了一下cv2的函数，直接算出harris的值
    mask=R>0.01*R.max()
    #一个相对阈值：maxx*0.01，然后掩码
    n, _=cv2.connectedComponents(mask.astype(np.uint8))
    #数一下连通块
    out=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
    out[cv2.dilate(mask.astype(np.uint8),None).astype(bool)]=(0,0,255)
    a.imshow(cv2.cvtColor(out,cv2.COLOR_BGR2RGB))
    a.set_title('size=%d, corners=%d'%(block,n-1))
    #n包含背景所以-1
    a.axis('off')
    print('size=%2d, corners=%d'%(block,n-1))
#最后输出
plt.tight_layout()
plt.savefig("harrisOutput.png")
plt.show()