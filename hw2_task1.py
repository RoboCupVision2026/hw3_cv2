import cv2
import numpy
import matplotlib.pyplot as plt

def sobel(gray):
    kernel_x = numpy.array([
        [-1 , 0 , 1],
        [-2 , 0 , 2],
        [-1 , 0 , 1]
    ],dtype=numpy.float32)

    kernel_y = numpy.array([
        [-1 , -2 , -1],
        [0 , 0 , 0],
        [1 , 2 , 1]
    ],dtype=numpy.float32)

    gx = cv2.filter2D(gray , cv2.CV_64F , kernel_x , borderType=cv2.BORDER_REPLICATE)
    gy = cv2.filter2D(gray , cv2.CV_64F , kernel_y , borderType=cv2.BORDER_REPLICATE)

    magnitude = numpy.sqrt(gx ** 2 + gy ** 2)

    magnitude = cv2.normalize(magnitude , None , 0 , 255 , cv2.NORM_MINMAX).astype(numpy.uint8)
    gx1 = cv2.normalize(numpy.abs(gx) , None , 0 , 255 , cv2.NORM_MINMAX).astype(numpy.uint8)
    gy1 = cv2.normalize(numpy.abs(gy) , None , 0 , 255 , cv2.NORM_MINMAX).astype(numpy.uint8)

    return gx1 , gy1 , magnitude

if __name__ == "__main__":
    img = cv2.imread("hw2_task1.jpg" , cv2.IMREAD_GRAYSCALE)

    gx , gy , mag = sobel(img)

    plt.subplot(2 , 2 , 1)
    plt.imshow(img , cmap="gray")
    plt.subplot(2 , 2 , 2)
    plt.imshow(gx , cmap="gray")
    plt.subplot(2 , 2 , 3)
    plt.imshow(gy , cmap="gray")
    plt.subplot(2 , 2 , 4)
    plt.imshow(mag , cmap="gray")

    plt.savefig("result.png")
    plt.show()        