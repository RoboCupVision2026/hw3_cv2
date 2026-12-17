import os
ROOT=os.path.dirname(os.path.abspath(__file__))
import matplotlib.pyplot as plt
import cv2
import numpy as np
def sobel():
    a=np.array([1,2,1],dtype=np.float32)
    b=np.array([-1,0,1],dtype=np.float32)
    k_x=np.outer(a,b)
    k_y=np.outer(b,a)
    return k_x,k_y
def sobel_filter(gray):
    Kx,Ky=sobel()
    img=gray.astype(np.float32)
    gx=cv2.filter2D(img,cv2.CV_32F,Kx)
    gy=cv2.filter2D(img,cv2.CV_32F,Ky)
    mag=np.hypot(gx,gy)
    return gx,gy,mag
def visualize(gray,gy,gx,mag,path):
    gx_vis=cv2.convertScaleAbs(gx)
    gy_vis=cv2.convertScaleAbs(gy)
    mag_vis=cv2.normalize(mag,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    plt.figure(figsize=(10,8))

    plt.subplot(2,2,1)
    plt.imshow(gray,cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(2,2,2)
    plt.imshow(gx_vis,cmap="gray")
    plt.title("Gx")
    plt.axis("off")

    plt.subplot(2,2,3)
    plt.imshow(gy_vis,cmap="gray")
    plt.title("Gy")
    plt.axis("off")

    plt.subplot(2,2,4)
    plt.imshow(mag_vis,cmap="gray")
    plt.title("Magnitude")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(path,dpi=150,bbox_inches="tight")
    plt.close()
    print(f"已经保存到{path}")

def run(img_path,out_path):
    img=cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"找不到图像")
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    gx,gy,mag=sobel_filter(gray)
    visualize(gray,gy,gx,mag,out_path)

if __name__=="__main__":
    img_path=os.path.join(ROOT,"imgs","input_img")
    out_path=os.path.join(ROOT,"imgs","output_img")
    os.makedirs(img_path,exist_ok=True)
    os.makedirs(out_path,exist_ok=True)
    img_path=os.path.join(ROOT,"imgs","input_img","my_milk_long.png")
    out_path=os.path.join(ROOT,"imgs","output_img","hw3_step1.png")
    run(img_path,out_path)