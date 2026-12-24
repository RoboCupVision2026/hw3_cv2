import pathlib
import numpy
import PIL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#创建sobel矩阵并使用它对图像矩阵进行处理,找出在x和y方向上的图像边缘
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

#主函数，在这里接受图像，将其转化成图像矩阵，然后再将它传入sobel函数进行处理，处理过程做可视化处理
FOLDER=pathlib.Path(__file__).resolve().parent
with PIL.Image.open(FOLDER/'input.jpg') as photo:
    gray=numpy.asarray(PIL.ImageOps.exif_transpose(photo).convert('L'))
    sobel_x,sobel_y,magnitude=sobel(gray)
    pictures=[('original',gray,255),('sobel_x',numpy.abs(sobel_x),magnitude.max()),('sobel_y',numpy.abs(sobel_y),magnitude.max()),('gradient picture',magnitude,magnitude.max())]
    fig,axes=plt.subplots(2,2,figsize=(8,8),layout='constrained')
    for ax,(title,picture,limit) in zip(axes.flat,pictures):
        ax.imshow(picture,cmap='gray',vmin=0,vmax=limit,interpolation='nearest')
        ax.set_title(title)
    output=FOLDER/'comparison.png'
    fig.savefig(output,dpi=150)
    plt.close(fig)
    print('图片保存到：',output)


