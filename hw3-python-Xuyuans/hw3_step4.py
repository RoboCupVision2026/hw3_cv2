import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

def equalization(gray):
    L = 256

    hist = np.bincount(gray.ravel(), minlength=L)

    p = hist.astype(np.float64) / gray.size

    cdf = np.cumsum(p)

    lut = np.clip(np.round((L - 1) * cdf), 0, 255).astype(np.uint8)#裁减取整

    eq = lut[gray]
    #等价于：
    # eq=np.zeros_like(gray)
    # for i in range(gray.shape[0]):
    #     for j in range(gray.shape[1]):
    #         value=gray[i][j]
    #         eq[i][j]=lut[value]

    return eq, hist, lut

def visualize(gray, eq, hist, eq_hist, path):
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(eq, cmap="gray", vmin=0, vmax=255)
    plt.title("Equalized")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.bar(np.arange(256), hist, width=1.0, color="gray")
    plt.title("Original histogram")
    plt.xlabel("gray level")
    plt.ylabel("count")
    plt.xlim([0, 255])

    plt.subplot(2, 2, 4)
    plt.bar(np.arange(256), eq_hist, width=1.0, color="gray")
    plt.title("Equalized histogram")
    plt.xlabel("gray level")
    plt.ylabel("count")
    plt.xlim([0, 255])

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已经保存到 {path}")

def run(img_path,out_path):
    img=cv2.imread(img_path)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    eq,hist,_=equalization(gray)
    eq_hist=np.bincount(eq.ravel(),minlength=256)
    visualize(gray,eq,hist,eq_hist,out_path)

if __name__ == "__main__":
    img_path = os.path.join(ROOT, "imgs", "input_img", "my_milk_long.png")
    out_path = os.path.join(ROOT, "imgs", "output_img", "hw3_step4.png")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    run(img_path, out_path)