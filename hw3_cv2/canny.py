from collections import deque
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_PATH=Path("/home/tianyi/下载/lena.jpg")
OUTPUT_PATH=Path(__file__).resolve().with_name("canny_result.png")
GAUSSIAN_SIGMA=1.4
HIGH_THRESHOLD_RATIO=0.20
LOW_THRESHOLD_RATIO=0.40

def gaussian_blur(gray,sigma):
    radius=int(np.ceil(3*sigma))
    offsets=np.arange(-radius,radius+1,dtype=np.float64)
    weights=np.exp(-0.5*(offsets/sigma)**2)
    weights/=weights.sum()
    height,width=gray.shape
    padded_x=np.pad(gray,((0,0),(radius,radius)),mode="reflect")
    horizontal=np.zeros_like(gray,dtype=np.float64)
    for index,weight in enumerate(weights):
        horizontal+=weight*padded_x[:,index:index+width]
    padded_y=np.pad(horizontal,((radius,radius),(0,0)),mode="reflect")
    blurred=np.zeros_like(horizontal)
    for index,weight in enumerate(weights):
        blurred+=weight*padded_y[index:index+height,:]
    return blurred

def central_gradient(blurred):
    padded=np.pad(blurred,1,mode="reflect")
    gx=(padded[1:-1,2:]-padded[1:-1,:-2])/2.0
    gy=(padded[2:,1:-1]-padded[:-2,1:-1])/2.0
    magnitude=np.sqrt(gx**2+gy**2)
    direction=np.degrees(np.arctan2(gy,gx))%180
    return magnitude,direction

def suppress_nonmaxima(magnitude,direction):
    center=magnitude[1:-1,1:-1]
    sectors=np.floor((direction[1:-1,1:-1]+22.5)/45).astype(np.int8)%4
    neighbors=(
        (magnitude[1:-1,:-2],magnitude[1:-1,2:]),
        (magnitude[:-2,:-2],magnitude[2:,2:]),
        (magnitude[:-2,1:-1],magnitude[2:,1:-1]),
        (magnitude[:-2,2:],magnitude[2:,:-2]),
    )
    suppressed=np.zeros_like(magnitude)
    interior=suppressed[1:-1,1:-1]
    for sector,(before,after) in enumerate(neighbors):
        keep=(sectors==sector)&(center>before)&(center>=after)
        interior[keep]=center[keep]
    return suppressed

def classify_edges(suppressed):
    high=float(suppressed.max())*HIGH_THRESHOLD_RATIO
    low=high*LOW_THRESHOLD_RATIO
    strong=(suppressed>0)&(suppressed>=high)
    weak=(suppressed>0)&(suppressed>=low)&(suppressed<high)
    return strong,weak,low,high

def track_edges(strong,weak):
    edges=strong.copy()
    rows,cols=edges.shape
    queue=deque(zip(*np.nonzero(strong)))
    while queue:
        y,x=queue.popleft()
        for ny in range(y-1,y+2):
            for nx in range(x-1,x+2):
                if 0<=ny<rows and 0<=nx<cols and weak[ny,nx] and not edges[ny,nx]:
                    edges[ny,nx]=True
                    queue.append((ny,nx))
    return edges.astype(np.uint8)*255

def opencv_canny(blurred,low,high):
    image=np.rint(blurred).astype(np.uint8)
    scale=8.0
    cv_low,cv_high=low*scale,high*scale
    return cv2.Canny(image,cv_low,cv_high,apertureSize=3,L2gradient=True)

def save_comparison(rgb,gray,blurred,magnitude,direction,suppressed,classified,edges,cv_edges,low):
    plt.rcParams["font.family"]="Noto Sans CJK SC"
    figure,panels=plt.subplots(2,5,figsize=(17.5,8.2))
    figure.subplots_adjust(left=0.02,right=0.98,top=0.935,bottom=0.09,wspace=0.065,hspace=0.30)
    gradient_max=float(magnitude.max()) or 1.0
    visible_directions=np.ma.masked_where((magnitude==0)|(magnitude<low),direction)
    panels[0,0].imshow(rgb)
    panels[0,1].imshow(gray,cmap="gray",vmin=0,vmax=255)
    panels[0,2].imshow(blurred,cmap="gray",vmin=0,vmax=255)
    panels[0,3].imshow(magnitude,cmap="gray",vmin=0,vmax=gradient_max)
    panels[0,4].set_facecolor("black")
    direction_map=panels[0,4].imshow(visible_directions,cmap="hsv",vmin=0,vmax=180)
    panels[1,0].imshow(suppressed,cmap="gray",vmin=0,vmax=gradient_max)
    panels[1,1].imshow(classified,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
    panels[1,2].imshow(edges,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
    panels[1,3].imshow(cv_edges,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
    manual_mask,cv_mask=edges>0,cv_edges>0
    overlap=np.zeros_like(rgb)
    overlap[manual_mask&cv_mask]=(255,255,255)
    overlap[manual_mask&~cv_mask]=(255,150,55)
    overlap[cv_mask&~manual_mask]=(0,255,0)
    panels[1,4].imshow(overlap,interpolation="nearest")
    titles=(
        "原图","灰度图","高斯平滑","梯度幅值","梯度方向",
        "非极大值抑制","双阈值","手写 Canny","cv2.Canny","边缘对比",
    )
    for panel,title in zip(panels.flat,titles):
        panel.set_title(title,fontsize=13,pad=9)
        panel.set_xticks([])
        panel.set_yticks([])
    colorbar_axis=panels[0,4].inset_axes([0.09,-0.087,0.82,0.035])
    colorbar=figure.colorbar(direction_map,cax=colorbar_axis,orientation="horizontal",ticks=[0,45,90,135,180])
    colorbar.set_ticklabels(["0°","45°","90°","135°","180°"])
    panels[1,4].set_xlabel("白：重合　橙：仅手写　绿：仅 OpenCV",fontsize=10,labelpad=9)
    figure.savefig(OUTPUT_PATH,dpi=160,bbox_inches="tight",pad_inches=0.18)
    plt.close(figure)

def main():
    bgr=cv2.imread(str(INPUT_PATH),cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"无法读取输入图像：{INPUT_PATH}")
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.float32)
    blurred=gaussian_blur(gray,GAUSSIAN_SIGMA)
    magnitude,direction=central_gradient(blurred)
    suppressed=suppress_nonmaxima(magnitude,direction)
    strong,weak,low,high=classify_edges(suppressed)
    classified=np.zeros_like(suppressed,dtype=np.uint8)
    classified[weak]=128
    classified[strong]=255
    edges=track_edges(strong,weak)
    cv_edges=opencv_canny(blurred,low,high)
    save_comparison(rgb,gray,blurred,magnitude,direction,suppressed,classified,edges,cv_edges,low)
    rows,cols=gray.shape
    print(f"输入尺寸 {cols}×{rows}，低阈值 {low:.2f}，高阈值 {high:.2f}")
    print(f"强边缘 {np.count_nonzero(strong)} 个，连接后边缘 {np.count_nonzero(edges)} 个")
    print(f"OpenCV 边缘 {np.count_nonzero(cv_edges)} 个，同位置重合 {np.count_nonzero(edges&cv_edges)} 个")
    print(f"对照图已保存到 {OUTPUT_PATH}")

if __name__=="__main__":
    main()
