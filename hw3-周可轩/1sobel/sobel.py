import pathlib as pl
import cv2
import matplotlib.pyplot as plt
import numpy as np

def sobel(img):
    ker_x = np.array([[-1, 0, 1],
                      [-2, 0, 2],
                      [-1, 0, 1]])
    ker_y = np.array([[-1, -2, -1], 
                      [0, 0, 0],
                      [1, 2, 1]])
    hgt, wid = img.shape
    padded = np.pad(img.astype(float), 1, mode = "edge") #边缘填充
    xx = np.zeros((hgt, wid), dtype = float)
    yy = np.zeros((hgt, wid), dtype = float)
    for i in range (hgt):
        for j in range (wid):
            now = padded[i : i + 3, j : j + 3]  # 取像素窗口
            xx[i, j] = (now * ker_x).sum()
            yy[i, j] = (now * ker_y).sum()

    res = np.sqrt(xx ** 2 + yy ** 2)  # 梯度幅值
    return xx, yy, res

def main():
    folder = pl.Path(__file__).resolve().parent
    img = cv2.imread(str(folder.parent / "image.png"), cv2.IMREAD_GRAYSCALE)
    
    xx, yy, ig = sobel(img)
    
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    
    fig, axes = plt.subplots(2, 2)
    mx = max(np.abs(xx).max(), np.abs(yy).max())
    res = [("原图", img, "gray", 0, 255),
           ("水平梯度", xx, "coolwarm", -mx, mx),
           ("垂直梯度", yy, "coolwarm", -mx, mx),
           ("梯度幅值", ig, "gray", 0, ig.max())]
    for ax, (name, pixels, cmap, low, high) in zip(axes.ravel(), res):
        ax.imshow(pixels, cmap = cmap, vmin = low, vmax = high)
        ax.set_title(name)
        ax.axis("off")

    fig.savefig(folder / "sobel.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
