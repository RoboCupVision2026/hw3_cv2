#统计频率转化cdf
import numpy as np
import cv2
gray = cv2.imread("input.jpg",0)
bcount = np.bincount(gray.ravel(),minlength=256)
cdf = np.cumsum(bcount)/bcount.sum()
lut = np.round(cdf*255).astype(np.uint8)

#建立映射
P,Q = gray.shape
gray_new = np.zeros([P,Q])
for p in range(P):
    for q in range(Q):
        gray_new[p,q] = lut[gray[p,q]]

#输出可视化结果
cv2.imwrite("balanced.png",gray_new)
bcount_new = np.bincount(gray_new.ravel().astype(np.uint8),minlength=256)
import matplotlib.pyplot as plt
fig , axes = plt.subplots(1,2)
axes[0].bar(range(256),bcount)
axes[0].set_title("original")
axes[1].bar(range(256),bcount_new)
axes[1].set_title("balanced")
plt.show()