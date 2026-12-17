import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from hw3_step1 import sobel_filter
ROOT=os.path.dirname(os.path.abspath(__file__))

def gaussian_blur(gray,ksize=5,sigma=1.4):
    return cv2.GaussianBlur(gray.astype(np.float32),(ksize,ksize),sigma)

def non_max_suppression(mag,angle):
    H,W=mag.shape[0],mag.shape[1]
    out=np.zeros_like(mag)
    for i in range(1,H-1):
        for j in range(1,W-1):
            a=angle[i,j]
            if a<22.5 or a>=157.5:
                n1,n2=mag[i,j-1],mag[i,j+1]
            elif a<67.5:
                n1,n2=mag[i-1,j-1],mag[i+1,j+1]
            elif a<112.5:
                n1,n2=mag[i-1,j],mag[i+1,j]
            else:
                n1,n2=mag[i-1,j+1],mag[i+1,j-1]
            if mag[i][j]>n1 and mag[i][j]>n2:
                out[i][j]=mag[i][j]
    return out

def double_threshold(nms,low,high):
    H,W=nms.shape
    strong=nms>=high
    weak=(nms<high)&(nms>low)

    edge=strong.copy()
    stack=list(zip(*np.where(strong)))
    while stack:
        a,b=stack.pop()
        for i in range(-1,2):
            for j in range(-1,2):
                if 0<=a+i<H and 0<=b+j<W:
                    if weak[a+i,b+j] and not edge[a+i,b+j]:
                        edge[a+i][b+j]=True
                        stack.append((a+i,b+j))
    return edge.astype(np.uint8)*255

def canny_manual(gray,ksize=5,sigma=1.4,low=50,high=100):
    blur=gaussian_blur(gray,ksize,sigma)
    gx,gy,mag=sobel_filter(blur)
    mag=(mag/(mag.max()+1e-12))*255.0#归一化好设置high和low
    angle=np.degrees(np.arctan2(gy,gx))
    angle[angle<0]+=180
    nms=non_max_suppression(mag,angle)
    edge=double_threshold(nms,low,high)
    return blur,mag,nms,edge

def visualize(gray,blur,mag,nms,edge,path,low=50,high=100):
    plt.figure(figsize=(12,8))

    plt.subplot(2,3,1)
    plt.imshow(gray,cmap="gray")
    plt.title("gray")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(blur, cmap="gray")
    plt.title("Gaussian Blur")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(mag, cmap="gray")
    plt.title("Magnitude")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(nms, cmap="gray")
    plt.title("NMS")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(edge, cmap="gray")
    plt.title("Canny Manual")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    edge_cv = cv2.Canny(gray, low, high)
    plt.imshow(edge_cv, cmap="gray", vmin=0, vmax=255)
    plt.title("cv2.Canny")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已经保存到 {path}")

def run(img_path,out_path):
    img=cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Not Found{img_path}")
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    blur,mag,nms,edge=canny_manual(gray)
    visualize(gray,blur,mag,nms,edge,out_path)

if __name__=="__main__":
    img_path=os.path.join(ROOT,"imgs","input_img","my_milk_long.png")
    out_path=os.path.join(ROOT,"imgs","output_img","hw3_step2.png")
    os.makedirs(os.path.dirname(out_path),exist_ok=True)
    run(img_path,out_path)