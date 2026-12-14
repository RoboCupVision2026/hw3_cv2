from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image,ImageOps

KERNEL_X=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=np.float32)
KERNEL_Y=KERNEL_X.T

def sobel(gray):
    gray=np.asarray(gray,dtype=np.float32)
    padded=np.pad(gray,1,mode="edge")
    neighborhoods=sliding_window_view(padded,(3,3))
    gx=np.einsum("ijmn,mn->ij",neighborhoods,KERNEL_X)
    gy=np.einsum("ijmn,mn->ij",neighborhoods,KERNEL_Y)
    return gx,gy,np.hypot(gx,gy)

def main():
    image_path=Path("/home/tianyi/下载/lena.jpg")
    output_path=Path(__file__).resolve().with_name("sobel_result.png")
    with Image.open(image_path)as source:
        rgb=ImageOps.exif_transpose(source).convert("RGB")
    gx,gy,magnitude=sobel(rgb.convert("L"))
    vmax=float(magnitude.max()) or 1.0
    fig,axes=plt.subplots(1,4,figsize=(13.6,4.2),layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("Original image")
    for ax,data,title in zip(
        axes[1:],
        (np.abs(gx),np.abs(gy),magnitude),
        (r"$|G_x|$",r"$|G_y|$","Gradient magnitude"),
    ):
        gradient_view=ax.imshow(data,cmap="gray",vmin=0,vmax=vmax)
        ax.set_title(title)
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(gradient_view,ax=axes[1:],shrink=0.82,pad=0.025,label="Response")
    fig.savefig(output_path,dpi=140,bbox_inches="tight",pad_inches=0.16)
    plt.close(fig)

if __name__=="__main__":
    main()