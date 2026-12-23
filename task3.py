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

#创建5x5高斯核(sigma=1,复用cv1作业task2、task3的Gaussion和mk_mgrid)
def Gaussion(x,y,sig):
    g = np.exp(-(x**2+y**2)/(2*sig**2))/(2*np.pi*sig**2)
    g = g/g.sum()
    return g

def mk_mgrid(size):
    h = (size-1)//2
    x,y = np.mgrid[-h:h+1,-h:h+1]
    return x,y

x_2,y_2 = mk_mgrid(5)
gauss = Gaussion(x_2,y_2,1.0)

#高斯加权(复用cv1作业task4的filtering_reflect,原来写死的P,Q改成img.shape,去掉astype(uint8)保留浮点给后面算R)
def filtering_reflect(img,kernel):
    P,Q = img.shape
    k = kernel.shape[0]
    p = (k-1)//2
    gray_reflect = np.zeros((P+k-1,Q+k-1))
    gray_reflect[p:P+p,p:Q+p] = img

    gray_reflect[0:p,p:p+Q] = img[p-1::-1,:]
    gray_reflect[2*p+P-1:P+p-1:-1,p:p+Q] = img[P-p:P,:]
    gray_reflect[p:p+P,0:p] = img[:,p-1::-1]
    gray_reflect[p:p+P,Q+2*p-1:Q+p-1:-1] = img[:,Q-p:Q]
    gray_reflect[0:p,0:p] = img[p-1::-1,p-1::-1]
    gray_reflect[0:p,Q+2*p-1:Q+p-1:-1] = img[p-1::-1,Q-p:Q]
    gray_reflect[P+2*p-1:P+p-1:-1,0:p] = img[P-p:P,p-1::-1]
    gray_reflect[P+2*p-1:P+p-1:-1,Q+2*p-1:Q+p-1:-1] = img[P-p:P,Q-p:Q]

    gray_new = np.zeros((P,Q))
    for i in range(P):
        for j in range(Q):
            org = gray_reflect[i:i+k,j:j+k]
            new = np.sum(kernel*org)
            gray_new[i,j] = new
    return gray_new

G_x = filtering_reflect(Ix_Ix,gauss)
G_xy = filtering_reflect(Ix_Iy,gauss)
G_y = filtering_reflect(Iy_Iy,gauss)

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