import pathlib
import numpy
import PIL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FOLDER=pathlib.Path(__file__).resolve().parent
def edge_padding(gray,p):
    h,w=gray.shape
    result=numpy.zeros((h+2*p,w+2*p),dtype=gray.dtype)
    for row in range(h+2*p):
        new_row=min(max(row-p,0),h-1)
        for col in range(w+2*p):
            new_col=min(max(col-p,0),w-1)
            result[row,col]=gray[new_row,new_col]
    return result

def convolve2d(gray,kernel,pad_mode='edge'):
    h,w=gray.shape
    size=kernel.shape[0]
    r=size//2
    img=gray.astype(numpy.float64)
    if pad_mode=='edge':
        padded=edge_padding(img,r)
    else:
        padded=numpy.pad(img,r,mode='constant',constant_values=0)
    out=numpy.zeros((h,w),dtype=numpy.float64)
    for row in range(h):
        for col in range(w):
            region=padded[row:row+size,col:col+size]
            out[row,col]=numpy.sum(region*kernel)
    return out

def sobel_kernels():
    kx=numpy.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=numpy.float64)
    ky=numpy.array([[-1,-2,-1],[0,0,0],[1,2,1]],dtype=numpy.float64)
    return kx,ky

def sobel_filter(gray):
    kx,ky=sobel_kernels()
    gx=convolve2d(gray,kx,pad_mode='edge')
    gy=convolve2d(gray,ky,pad_mode='edge')
    magnitude=numpy.sqrt(gx*gx+gy*gy)
    direction=numpy.arctan2(gy,gx)
    return gx,gy,magnitude,direction

def load_gray_image():
    for name in ('input.jpg',):
        path=FOLDER/name
        if path.is_file():
            with PIL.Image.open(path) as photo:
                img=PIL.ImageOps.exif_transpose(photo).convert('L')
                img.thumbnail((480,480))
                return numpy.asarray(img)
    sample=pathlib.Path(matplotlib.get_data_path())/'sample_data'/'grace_hopper.jpg'
    with PIL.Image.open(sample) as photo:
        img=photo.convert('L').crop((96,48,416,368))
        img.thumbnail((480,480))
        return numpy.asarray(img)

gray=load_gray_image()
gx,gy,mag,_=sobel_filter(gray)
PIL.Image.fromarray(gray).save(FOLDER/'original_gray.png')
fig,axes=plt.subplots(2,2,figsize=(9,9),layout='constrained')
axes[0,0].imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
axes[0,0].set_title('Original')
vmax_grad=max(numpy.abs(gx).max(),numpy.abs(gy).max())
axes[0,1].imshow(gx,cmap='gray',vmin=-vmax_grad,vmax=vmax_grad,interpolation='nearest')
axes[0,1].set_title('Sobel Gx')
axes[1,0].imshow(gy,cmap='gray',vmin=-vmax_grad,vmax=vmax_grad,interpolation='nearest')
axes[1,0].set_title('Sobel Gy')
axes[1,1].imshow(mag,cmap='gray',vmin=0,vmax=mag.max(),interpolation='nearest')
axes[1,1].set_title('Gradient magnitude')
out=FOLDER/'result.png'
fig.savefig(out,dpi=150)
plt.close(fig)
mag_norm=mag/mag.max()*255.0 if mag.max()>0 else mag
PIL.Image.fromarray(mag_norm.astype(numpy.uint8)).save(FOLDER/'sobel_magnitude.png')
print('对比图已保存：',out)