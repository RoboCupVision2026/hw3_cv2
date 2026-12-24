import pathlib
import numpy
from PIL import Image,ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#统计每个灰度值出现的次数,并对图片的灰度进行均衡化
def histogram_equalize(gray):
    h,w=gray.shape
    hist=numpy.zeros(256, dtype=numpy.int64)
    for row in range(h):
        for col in range(w):
            value=gray[row,col]
            hist[value]=hist[value]+1
    total=h*w
    cdf=numpy.zeros(256,dtype=numpy.float64)
    transition=numpy.zeros(256,dtype=numpy.uint8)
    count=0
    for k in range(256):
        count=count+hist[k]
        cdf[k]=count/total
        transition[k]=int(255*cdf[k]+0.5)
    result=numpy.zeros_like(gray)
    for row in range(h):
        for col in range(w):
            k=gray[row,col]
            result[row,col]=transition[k]
    return result

FOLDER=pathlib.Path(__file__).resolve().parent
with Image.open(FOLDER/'input.jpg') as photo:
    gray=numpy.asarray(ImageOps.exif_transpose(photo).convert('L'))
    result=histogram_equalize(gray)
    fig,axes=plt.subplots(1,2,figsize=(6,3),layout='constrained')
    axes[0].imshow(gray,cmap='gray',vmin=0,vmax=255)
    axes[0].set_title('original')
    axes[1].imshow(result,cmap='gray',vmin=0,vmax=255)
    axes[1].set_title('equalized')
    fig.savefig(FOLDER/'result_of_histogram_equlization.png',dpi=150)
    plt.close(fig)
    print("图片已保存在：", FOLDER)

