import pathlib
import numpy
import cv2
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#对函数进行sobel处理，得到两个方向上的梯度分量，用于后续计算角点响应值矩阵
def sobel(gray):
    kernel_x=numpy.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=numpy.float64)
    kernel_y=numpy.array([[-1,-2,-1],[0,0,0],[1,2,1]],dtype=numpy.float64)
    height,width=gray.shape
    padded=numpy.pad(gray,1,mode='edge')
    sobel_x=numpy.zeros((height,width),dtype=numpy.float64)
    sobel_y=numpy.zeros((height,width),dtype=numpy.float64)
    for row in range(height):
        for col in range(width):
            region=padded[row:row+3,col:col+3]
            sobel_x[row,col]=numpy.sum(region*kernel_x)
            sobel_y[row,col]=numpy.sum(region*kernel_y)
    return sobel_x,sobel_y

#对得到的角点响应值矩阵进行非极大值抑制，选出要被识别的角点
def non_maximum_suppression(response,candidates,radius):
    h,w=response.shape
    corners=[]
    for row in range(h):
        for col in range(w):
            if candidates[row,col]==True:
                top=max(0,row-radius)
                bottom=min(h,row+radius)
                left=max(0,col-radius)
                right=min(w,col+radius)
                region=response[top:bottom+1,left:right+1]
                if response[row,col]==region.max():
                    corners.append((row,col))
    return corners

def harris(gray,k,radio,radius):
    sobel_x,sobel_y=sobel(gray)
    A=cv2.GaussianBlur(sobel_x**2,(7,7),1.5)
    B=cv2.GaussianBlur(sobel_y*sobel_x,(7,7),1.5)
    C=cv2.GaussianBlur(sobel_y**2,(7,7),1.5)
    det=A*C-B*B
    tr=A+C
    response=det-k*tr**2
    yvzhi=radio*response.max()
    candidates=response>yvzhi
    corners=non_maximum_suppression(response,candidates,radius)
    return response,candidates,corners

FOLDER=pathlib.Path(__file__).resolve().parent
with Image.open(FOLDER/'input.jpg') as photo:
    image=ImageOps.exif_transpose(photo).convert('RGB')
    gray=numpy.asarray(image.convert('L'))
    response,candidates,corners=harris(gray,0.04,0.05,5)
    mark=numpy.array(image)
    for row,col in corners:
        cv2.circle(mark,(int(col),int(row)),4,(255,30,30),2)
    Image.fromarray(mark).save(FOLDER/'harris_corners.png')
    fig,axes=plt.subplots(1,2,figsize=(6,3),layout='constrained')
    axes[0].imshow(gray,cmap='gray',vmin=0,vmax=255)
    axes[0].set_title('Gray')
    axes[1].imshow(mark)
    axes[1].set_title('harris_corners')
    fig.savefig(FOLDER / 'harris_comparison.png', dpi=150)
    plt.close(fig)
    print('图片保存在',FOLDER)

