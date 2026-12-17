import numpy as np
import os
import matplotlib.pyplot as plt
import cv2

ROOT=os.path.dirname(os.path.abspath(__file__))

def harris_response(gray,k=0.04,win=3):
    gray=gray.astype(np.float32)/255.0
    Ix=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)    
    Iy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    Ixx=Ix*Ix
    Iyy=Iy*Iy
    Ixy=Ix*Iy
    Sxx=cv2.GaussianBlur(Ixx,(win,win),0)
    Syy=cv2.GaussianBlur(Iyy,(win,win),0)
    Sxy=cv2.GaussianBlur(Ixy,(win,win),0)
    det=Sxx*Syy-Sxy*Sxy
    trace=Sxx+Syy
    R=det-k*(trace*trace)
    return R 

def detect_corner(R,min=0.01):
    R=R/(np.abs(R).max()+1e-12)
    local_max=cv2.dilate(R,np.ones((3,3),np.uint8))
    corner=(R>min)&(R==local_max)
    y,x=np.where(corner)
    return list(zip(x,y)),R

def draw_corners(img,corners,r=3,color=(0,0,255)):
    vis=img.copy()
    for x,y in corners:
        cv2.circle(vis,(x,y),r,color,1)
    return vis

def visualize(img_bgr, R, corners, path):
    vis = draw_corners(img_bgr, corners)
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    R_vis = cv2.normalize(R, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(vis_rgb)
    plt.title(f"Harris corners")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(R_vis, cmap="gray", vmin=0, vmax=255)
    plt.title("R")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已经保存到 {path}")

def run(img_path,out_path):
    img=cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"NotFound")
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    R=harris_response(gray)
    corners,_=detect_corner(R)
    visualize(img,R,corners,out_path)

if __name__=="__main__":
    img_path = os.path.join(ROOT, "imgs", "input_img", "my_milk_long.png")
    out_path = os.path.join(ROOT, "imgs", "output_img", "hw3_step3.png")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    run(img_path, out_path)