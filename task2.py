import cv2
import numpy as np

#读图完成计算（）复用task1
#创建sobel核
import numpy as np
sobel_x = np.array([[1,0,-1],[2,0,-2],[1,0,-1]])
sobel_y = np.array([[1,2,1],[0,0,0],[-1,-2,-1]])

#定义sobel运算
def sobel(origin,kernel):
    s = np.sum(origin*kernel)
    return s

#导入图片
import cv2
gray = cv2.imread("input.jpg",0)
P,Q = gray.shape

#循环划窗完成计算并输出图
value = np.zeros([P-2,Q-2])
direction = np.zeros([P-2,Q-2])
for p in range(P-2):
    for q in range(Q-2):
        org = gray[p:p+3,q:q+3]
        G_x = sobel(org,sobel_x)
        G_y = sobel(org,sobel_y)
        value[p,q] = np.sqrt(G_x**2+G_y**2)
        direction[p,q] = np.arctan2(G_y,G_x)

#NMS
drc_num = ((abs(direction)+np.pi/8)/(np.pi/4)).astype(np.uint8) % 4
nms = value.copy()
for p in range(1, P-3):
    for q in range(1, Q-3):
        if drc_num[p,q] == 0:
            a, b = value[p,q-1], value[p,q+1]
        elif drc_num[p,q] == 1:
            a, b = value[p-1,q-1], value[p+1,q+1]
        elif drc_num[p,q] == 2:
            a, b = value[p-1,q], value[p+1,q]
        else:
            a, b = value[p-1,q+1], value[p+1,q-1]
        if not (value[p,q] >= a and value[p,q] >= b):
            nms[p,q] = 0
cv2.imwrite("nms.png",nms)

#阈值选取
nz = nms[nms>0]
low = np.percentile(nz,75)
high = 2.5*low

#判定选取
is_strong = np.zeros([P-2,Q-2]).astype(bool)
for p in range(P-2):
    for q in range(Q-2):
        if nms[p,q] >= high:
            is_strong[p,q] = True
changed = True
while changed:
    changed = False
    for p in range(1,P-3):
        for q in range(1,Q-3):
            if nms[p,q] >= low and nms[p,q] < high and not is_strong[p,q]:
                if is_strong[p-1:p+2,q-1:q+2].any():
                    is_strong[p,q] = True
                    changed = True

#可视化输出
final = np.zeros([P-2,Q-2]).astype(np.uint8)
final[is_strong] = 255
cv2.imwrite("edges.png", final)
canny = cv2.Canny(gray, low, high)
import matplotlib.pyplot as plt
fig , axes = plt.subplots(2,2)
axes[0,0].imshow(cv2.imread("vis.png",0), cmap="gray", vmin=0, vmax=255)
axes[0,0].set_title("gradient")
axes[0,1].imshow(cv2.imread("nms.png",0), cmap="gray", vmin=0, vmax=255)
axes[0,1].set_title("nms")
axes[1,0].imshow(cv2.imread("edges.png",0), cmap="gray", vmin=0, vmax=255)
axes[1,0].set_title("edges")
axes[1,1].imshow(canny, cmap="gray", vmin=0, vmax=255)
axes[1,1].set_title("canny")
plt.show()