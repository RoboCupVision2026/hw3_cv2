import cv2
import matplotlib.pyplot as plt

img_path=input("请输入想处理的图片的路径：")
img=cv2.imread(img_path)
if img is None:
    raise FileNotFoundError("图片读取失败，请检查路径是否正确")
img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
gaussblursize=int(input("请根据图片情况输入合适高斯滤波核大小(奇数):"))
sobelsize=int(input("请根据图片情况输入合适的Sobel核大小(奇数):"))
gausssize=9
img_blur=cv2.GaussianBlur(img_gray,(gausssize,gausssize),0)

Ix=cv2.Sobel(img_blur,cv2.CV_32F,1,0,ksize=sobelsize)
Iy=cv2.Sobel(img_blur,cv2.CV_32F,0,1,ksize=sobelsize)

Ix2=Ix**2
Iy2=Iy**2
Ixy=Ix*Iy

Sxx=cv2.GaussianBlur(Ix2,(gausssize,gausssize),0)
Syy=cv2.GaussianBlur(Iy2,(gausssize,gausssize),0)
Sxy=cv2.GaussianBlur(Ixy,(gausssize,gausssize),0)

k=0.04
R=Sxx*Syy-Sxy**2-k*(Sxx+Syy)**2

yuzhi=0.1*R.max()
corner_marker=R>yuzhi

h,w=R.shape
corners=[]
for i in range(1,h-1):
    for j in range(1,w-1):
        if corner_marker[i,j] and R[i,j]==R[i-1:i+2,j-1:j+2].max():
            corners.append((j,i))
img_out=img.copy()
for x,y in corners:
    cv2.circle(img_out,(x,y),3,(0,0,255),-1)

plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
plt.title("原图")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(img_out,cv2.COLOR_BGR2RGB))
plt.title("角点检测结果")
plt.axis("off")

plt.tight_layout()
plt.show()