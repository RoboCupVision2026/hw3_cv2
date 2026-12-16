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
vis = (value / value.max() * 255).astype(np.uint8)
cv2.imwrite("vis.png", vis)
drc = ((direction+np.pi)/(2*np.pi)*255).astype(np.uint8)
cv2.imwrite("drc.png", drc)