import pathlib
import numpy
from PIL import Image,ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from collections import deque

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
    magnitude=numpy.sqrt(sobel_x**2+sobel_y**2)
    return sobel_x,sobel_y,magnitude

def non_maximum_suppression(magnitude,angle):
    height,width=numpy.shape(magnitude)
    thin=numpy.zeros_like(magnitude)
    for row in range(1,height-1):
        for col in range(1,width-1):
            direction=angle[row,col]
            if direction>=157.5 or direction<22.5:
                dx,dy=1,0
            elif direction<67.5:
                dx,dy=1,1
            elif direction<112.5:
                dx,dy=0,1
            else:
                dx,dy=-1,1
            qian=magnitude[row-dy,col-dx]
            hou=magnitude[row+dy,col+dx]
            center=magnitude[row,col]
            if center>qian and center>=hou:
                thin[row,col]=center
    return thin

def hysteresis(strong,weak):
    h,w=numpy.shape(strong)
    result=strong.copy()
    wait_exam=deque()
    for row in range(h):
        for col in range(w):
            if strong[row,col]==True:
                wait_exam.append((row,col))
    while wait_exam:
        row,col=wait_exam.popleft()
        for hang in range(max(0,row-1),min(h,row+2)):
            for lie in range(max(0,col-1),min(w,col+2)):
                if weak[hang,lie]==True and result[hang,lie]==False:
                    result[hang,lie]=True
                    wait_exam.append((hang,lie))
    return result.astype(numpy.uint8)*255

def canny(gray,low,high,sigma):
    blurred=cv2.GaussianBlur(gray,(5,5),sigma)
    sobel_x,sobel_y,magnitude=sobel(blurred)
    angle = numpy.degrees(numpy.arctan2(sobel_y,sobel_x))%180
    thin=non_maximum_suppression(magnitude,angle)
    strong=thin>=high
    weak=(thin<high)&(thin>=low)
    result=hysteresis(strong,weak)
    return magnitude,thin,result

FOLDER=pathlib.Path(__file__).resolve().parent
with Image.open(FOLDER/'input.jpg') as photo:
    gray=numpy.asarray(ImageOps.exif_transpose(photo).convert('L'))
    magnitude,thin,result=canny(gray,40,100,1.2)
    Image.fromarray(result).save(FOLDER/'result.png')
    limits=[255,magnitude.max(),magnitude.max(),255]
    pictures=[gray,magnitude,thin,result]
    titles=['Gray','Magnitude','non_maximum_supperssion','result of canny']
    fig,axes = plt.subplots(2,2,figsize=(8,8),layout='constrained')
    for ax,image,title,upper in zip(axes.flat, pictures, titles, limits):
        ax.imshow(image, cmap='gray', vmin=0, vmax=upper, interpolation='nearest')
        ax.set_title(title)
    fig.savefig(FOLDER / 'canny_comparison.png', dpi=180)
    plt.close(fig)
    print('图片保存在', FOLDER)