from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def harris_response_func(gx,gy,window_size,sigma=1.5,k=0.04):
    kernel_size=(window_size,window_size)
    a=cv2.GaussianBlur(gx*gx,kernel_size,sigma)
    b=cv2.GaussianBlur(gx*gy,kernel_size,sigma)
    c=cv2.GaussianBlur(gy*gy,kernel_size,sigma)
    
    return a*c-b*b-k*(a+c)**2

def find_corners(response,threshold,radius=3):
    height,width=response.shape
    padded=np.pad(response,radius,mode='constant',constant_values=-np.inf)
    size=2*radius+1
    corners=np.zeros((height,width),dtype=bool)
    
    for y in range(height):
        for x in range(width):
            if response[y,x]>threshold:
                window=padded[y:y+size,x:x+size]
                if response[y,x]==np.max(window):
                    corners[y,x]=True
    return np.nonzero(corners)

if __name__=='__main__':
    path=Path(__file__).resolve().parent
    with Image.open(path/'test_image.png') as image:
        o_image=np.asarray(image.convert('RGB'))
        gray=np.asarray(image.convert('L'))
    
    blurred=cv2.GaussianBlur(gray.astype(np.float32),(5,5),1.0)
    gx=cv2.Sobel(blurred,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(blurred,cv2.CV_32F,0,1,ksize=3)
    window_sizes=[3,5,7]
    responses=[]
    for size in window_sizes:
        response=harris_response_func(gx,gy,size)
        responses.append(response)
    threshold=0.01*max(np.percentile(responses[1],99.999),0)
    display_limit=max(np.percentile(responses[1],99.9),1)

    plt.figure(figsize=(13,7))
    for i,size in enumerate(window_sizes):
        response=responses[i]
        rows,cols=find_corners(response,threshold)
        
        plt.subplot(2,3,i+1)
        plt.imshow(response,cmap='magma',vmin=0,vmax=display_limit)
        plt.title(f'{size}*{size} window')
        plt.axis('off')
        plt.subplot(2,3,i+4)
        plt.imshow(o_image)
        plt.scatter(cols,rows,s=5,color='red',edgecolors='white',linewidths=0.35)
        plt.title(f'{len(rows)} corners')
        plt.axis('off')
    
    plt.tight_layout()
    save_path=path/'harris_result.png'
    plt.savefig(save_path,dpi=300)
    plt.show()
