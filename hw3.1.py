import numpy as np
import cv2

import matplotlib.pyplot as plt

def load_image(path=None):
    if path is None:
        path = '2.jpg'
        img = cv2.imread(path)
        if img is not None:
            return img
    img = np.full((400,400,3),80,np.uint8)
    cv2.rectangle(img,(1000,100),(300,300),(255,255,255),-1)
    cv2.line(img,(50,350),(350,50),(255,255,255),3)
    return img
def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    return img
def t1_sobel(gray):
    sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    sobel_y = np.array([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=np.float32)
    gx = cv2.filter2D(gray, -1, sobel_x)
    gy = cv2.filter2D(gray, -1, sobel_y)
    g = np.sqrt(gx**2 + gy**2)
    g = (g / g.max() * 255).astype(np.uint8)
    return g
def show_result(gray,gx,gy,g):
    fig,ax = plt.subplots(1,4,figsize=(10,10))
    ax[0].imshow(gray,cmap='gray'); ax[0].set_title('Original')
    ax[1].imshow(gx,cmap='gray'); ax[1].set_title('X_direction')
    ax[2].imshow(gy,cmap='gray'); ax[2].set_title('Y_direction')
    ax[3].imshow(g,cmap='gray'); ax[3].set_title('Gradient Magnitude')
    for a in ax:
        a.axis('off')  
    plt.tight_layout()
    plt.savefig('t1_sobel.png',dpi=150)
    plt.show()

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    img = load_image(path)
    gray = to_gray(img)
    g = t1_sobel(gray)
    sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    sobel_y = np.array([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=np.float32)
    gx = cv2.filter2D(gray, -1, sobel_x)
    gy = cv2.filter2D(gray, -1, sobel_y)
    show_result(gray,gx,gy,g)