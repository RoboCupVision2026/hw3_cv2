from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def nms(magn,dir):
    height,width=magn.shape
    angle=np.degrees(dir)%180
    suppressed=np.zeros((height,width),dtype=np.float32)

    for y in range(1,height-1):
        for x in range(1,width-1):
            theta=angle[y,x]
            if theta<22.5 or theta>=157.5:
                before=magn[y,x-1]
                after=magn[y,x+1]
            elif theta<67.5:
                before=magn[y-1,x-1]
                after=magn[y+1,x+1]
            elif theta<112.5:
                before=magn[y-1,x]
                after=magn[y+1,x]
            else:
                before=magn[y+1,x-1]
                after=magn[y-1,x+1]
            
            if magn[y,x]>before and magn[y,x]>=after:
                suppressed[y,x]=magn[y,x]

    return suppressed

def link_edges(strong,weak):
    edges=strong.copy()
    height,width=edges.shape
    stack=[]
    
    for i in range(height):
        for j in range(width):
            if strong[i,j]:
                stack.append((i,j))
    
    while stack:
        y,x=stack.pop()
        for ny in range(max(0,y-1),min(height,y+2)):
            for nx in range(max(0,x-1),min(width,x+2)):
                if weak[ny,nx] and not edges[ny,nx]:
                    edges[ny,nx]=True
                    stack.append((ny,nx))
    
    return edges

def canny(image,low,high,sigma=1.0):
    height,width=image.shape
    blurred=cv2.GaussianBlur(np.array(image,dtype=np.float32),(5,5),sigma)
    gx=cv2.Sobel(blurred,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(blurred,cv2.CV_32F,0,1,ksize=3)
    magn=np.hypot(gx,gy)
    dir=np.arctan2(gy,gx)
    suppressed=nms(magn,dir)
    strong=np.zeros((height,width),dtype=bool)
    weak=np.zeros((height,width),dtype=bool)

    for i in range(height):
        for j in range(width):
            if suppressed[i,j]>=high:
                strong[i,j]=True
            elif suppressed[i,j]>=low:
                weak[i,j]=True
    edges=link_edges(strong,weak)
    thresholded=255*strong.astype(np.uint8)+100*weak.astype(np.uint8)
    return blurred,magn,suppressed,thresholded,edges

if __name__=='__main__':
    path=Path(__file__).resolve().parent
    with Image.open(path/'test_image.png') as image:
        gray=np.asarray(image.convert('L'))

    low,high=25,65
    blurred,magn,suppressed,thresholded,edges=canny(gray,low,high)
    magn_limit=max(np.percentile(magn,99),1)

    plt.figure(figsize=(13,7))
    plt.subplot(2,3,1)
    plt.imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title('Original (grayscale)')
    plt.axis('off')
    plt.subplot(2,3,2)
    plt.imshow(blurred,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title('Gaussian blur')
    plt.axis('off')
    plt.subplot(2,3,3)
    plt.imshow(magn,cmap='gray',vmin=0,vmax=magn_limit,interpolation='nearest')
    plt.title('Gradient magnitude')
    plt.axis('off')
    plt.subplot(2,3,4)
    plt.imshow(suppressed,cmap='gray',vmin=0,vmax=magn_limit,interpolation='nearest')
    plt.title('Non-maximum suppression')
    plt.axis('off')
    plt.subplot(2,3,5)
    plt.imshow(thresholded,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title(f'Double threshold ({low}, {high})')
    plt.axis('off')
    plt.subplot(2,3,6)
    plt.imshow(edges,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    plt.title('Linked edges')
    plt.axis('off')

    plt.tight_layout()
    save_path=path/'canny_result.png'
    plt.savefig(save_path,dpi=300)
    plt.show()
