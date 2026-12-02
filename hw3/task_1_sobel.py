from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def sobel(image):
    image=np.array(image,dtype=np.float32)
    height,width=image.shape
    padded=np.pad(image,1,mode='reflect')
    kernel_x=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=np.float32)
    kernel_y=kernel_x.T
    gx=np.zeros_like(image)
    gy=np.zeros_like(image)
    
    for y in range(height):
        for x in range(width):
            window=padded[y:y+3,x:x+3]
            gx[y,x]=np.sum(window*kernel_x)
            gy[y,x]=np.sum(window*kernel_y)
    return gx,gy

if __name__=='__main__':
    path=Path(__file__).resolve().parent
    with Image.open(path/'test_image.png') as image:
        gray=np.asarray(image.convert('L'))

    gx,gy=sobel(gray)
    magnitude=np.hypot(gx,gy)
    limit=max(np.percentile(np.abs(gx),99),np.percentile(np.abs(gy),99),1)
    magnitude_limit=max(np.percentile(magnitude,99),1)
    
    plt.subplot(2,2,1)
    plt.imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title('Original (grayscale)')
    plt.axis('off')
    plt.subplot(2,2,2)
    plt.imshow(gx,cmap='RdBu_r',vmin=-limit,vmax=limit)
    plt.title('Horizontal derivative')
    plt.axis('off')
    plt.subplot(2,2,3)
    plt.imshow(gy,cmap='RdBu_r',vmin=-limit,vmax=limit)
    plt.title('Vertical derivative')
    plt.axis('off')
    plt.subplot(2,2,4)
    plt.imshow(magnitude,cmap='gray',vmin=0,vmax=magnitude_limit)
    plt.title('Gradient magnitude')
    plt.axis('off')
    
    plt.tight_layout()
    save_path=Path(__file__).parent/'sobel_result.png'
    plt.savefig(save_path,dpi=300)
    plt.show()