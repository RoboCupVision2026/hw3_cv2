#Ix,Iy(复用task1)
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
Ix_Ix = np.zeros([P-2,Q-2])
Ix_Iy = np.zeros([P-2,Q-2])
Iy_Iy = np.zeros([P-2,Q-2])
for p in range(P-2):
    for q in range(Q-2):
        org = gray[p:p+3,q:q+3]
        gx = sobel(org,sobel_x)
        gy = sobel(org,sobel_y)
        Ix_Ix[p,q] = gx**2
        Ix_Iy[p,q] = gy*gx
        Iy_Iy[p,q] = gy**2

#高斯加权
G_x = cv2.GaussianBlur(Ix_Ix, (5,5), 1)
G_y = cv2.GaussianBlur(Iy_Iy, (5,5), 1)
G_xy = cv2.GaussianBlur(Ix_Iy, (5,5), 1)

#计算R
alpha = 0.05
R = (G_x*G_y-G_xy*G_xy)-alpha*(G_x+G_y)**2

#阈值标定
is_corner = np.zeros([P-2,Q-2]).astype(bool)
for p in range(1,P-3):
    for q in range(1,Q-3):
        if R[p,q] >= 0.01*R.max():
            if R[p,q] >= R[p-1:p+2,q-1:q+2].max():
                is_corner[p,q] = True

color = cv2.imread("input.jpg")
color[1:P-1, 1:Q-1][is_corner] = (0,0,255)
cv2.imwrite("corners.png", color)