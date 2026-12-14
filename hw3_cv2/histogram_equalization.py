from pathlib import Path
import cv2
import numpy as np
from matplotlib.figure import Figure

SOURCE=Path("/home/tianyi/下载/lena.jpg")
OUTPUT=Path(__file__).resolve().parent
FONT="Noto Sans CJK SC"


def equalize(y):
    hist=np.bincount(y.ravel(),minlength=256)
    cdf=hist.cumsum()
    first=cdf[y.min()]
    ratio=(cdf-first)/(y.size-first)
    table=np.clip(np.rint(255*ratio),0,255).astype(np.uint8)
    new_y=table[y]
    return new_y,hist,table


def compare(original,y,result,new_y,hist,table):
    new_hist=np.bincount(new_y.ravel(),minlength=256)
    fig=Figure(figsize=(12,6.4),dpi=150,facecolor="white")
    axes=fig.subplots(2,3,gridspec_kw={"height_ratios":[1,0.43]})
    fig.subplots_adjust(left=0.045,right=0.976,top=0.925,bottom=0.065,wspace=0.155,hspace=0.14)
    photos=(cv2.cvtColor(original,cv2.COLOR_BGR2RGB),y,cv2.cvtColor(result,cv2.COLOR_BGR2RGB))
    titles=("原图","亮度 Y","均衡化后")
    for ax,photo,title in zip(axes[0],photos,titles):
        ax.imshow(photo,cmap="gray",vmin=0,vmax=255)
        ax.set_title(title,family=FONT,fontsize=13,pad=10)
        ax.set_axis_off()

    left,middle,right=axes[1]
    levels=np.arange(256)
    limit=max(hist.max(),new_hist.max())*1.08
    for ax,counts,color in [(left,hist,"#32658C"),(right,new_hist,"#138478")]:
        ax.bar(levels,counts,width=1,color=color)
        ax.set_ylim(0,limit)
        ax.locator_params(axis="y",nbins=2)
    middle.plot(levels,levels,"--",color="#A3AFBC")
    middle.plot(levels,table,color="#B45227",linewidth=2.3)
    ticks=[0,128,255]
    middle.set(ylim=(0,255),yticks=ticks)
    for ax in axes[1]:
        ax.set(xlim=(-0.5,255.5),xticks=ticks)
        ax.tick_params(length=0,labelsize=9,colors="#546474")
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E2E8EE")
        ax.spines[:].set_visible(False)
    fig.savefig(OUTPUT/"histogram_compare.png")


def main():
    original=cv2.imread(str(SOURCE),cv2.IMREAD_COLOR)
    y,cr,cb=cv2.split(cv2.cvtColor(original,cv2.COLOR_BGR2YCrCb))
    new_y,hist,table=equalize(y)
    merged=cv2.merge((new_y,cr,cb))
    result=cv2.cvtColor(merged,cv2.COLOR_YCrCb2BGR)
    path=OUTPUT/"histogram_equalized.png"
    cv2.imwrite(str(path),result)
    compare(original,y,result,new_y,hist,table)
    print(f"Y 通道范围 {y.min()}～{y.max()} → {new_y.min()}～{new_y.max()}")
    print(f"Y 通道标准差 {y.std():.2f} → {new_y.std():.2f}，图片已保存到 {OUTPUT}")


if __name__=="__main__":
    main()
