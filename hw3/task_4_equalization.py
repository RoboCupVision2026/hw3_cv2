from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def equalize(gray):
    height,width=gray.shape
    size=height*width
    nums=[]
    pos=[]
    final_nums=[]
    final_pic=np.zeros((height,width),dtype=np.uint8)
    maxn=0
    for i in range(256):
        nums.append(0)
        pos.append([])
        final_nums.append(0)
    for i in range(height):
        for j in range(width):
            nums[gray[i,j]]+=1
            pos[gray[i,j]].append((i,j))
    pr=[nums[0]/size]
    for i in range(1,256):
        pr.append(nums[i]/size+pr[i-1])
    for i in range(256):
        maxn=max(maxn,nums[i])
        trans_nums=int(pr[i]*255+0.5)
        final_nums[trans_nums]+=nums[i]
        for p in pos[i]:
            final_pic[p[0],p[1]]=trans_nums
    return nums,maxn,final_nums,final_pic

if __name__=='__main__':
    path=Path(__file__).resolve().parent
    with Image.open(path/'test_image.png') as image:
        gray=np.asarray(image.convert('L'))
    
    nums,maxn,final_nums,final_pic=equalize(gray)
    maxn+=1000
    gray_level=np.arange(256)

    plt.subplot(2,2,1)
    plt.imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title('Original (grayscale)')
    plt.axis('off')
    plt.subplot(2,2,2)
    plt.imshow(final_pic,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    plt.title('Equalized (grayscale)')
    plt.axis('off')
    plt.subplot(2,2,3)
    plt.bar(gray_level,nums,width=1)
    plt.xlim(-0.5,255.5)
    plt.ylim(0,maxn)
    plt.xlabel('Gray level')
    plt.ylabel('Pixel count')
    plt.subplot(2,2,4)
    plt.bar(gray_level,final_nums,width=1)
    plt.xlim(-0.5,255.5)
    plt.ylim(0,maxn)
    plt.xlabel('Gray level')
    plt.ylabel('Pixel count')

    plt.tight_layout()
    save_path=path/'equalization_result.png'
    plt.savefig(save_path,dpi=300)
    plt.show()
