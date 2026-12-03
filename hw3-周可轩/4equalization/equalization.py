import pathlib as pl
import cv2
import matplotlib.pyplot as plt
import numpy as np

def histogram(img):
    hist = np.zeros(256, dtype = int)
    for value in img.ravel():
        hist[value] += 1
    return hist

def equalize(img, hist):
    cdf = hist.cumsum() 
    fst = int(img.min())
    cmin = cdf[fst]
    if cmin == img.size:
        return img.copy()
    now = np.zeros(256, dtype=np.uint8)  #映射表
    for i in range(fst, 256):
        now[i] = round(255 * (cdf[i] - cmin) / (img.size - cmin))
    return now[img]  #按原灰度查表

def main():
    folder = pl.Path(__file__).resolve().parent
    img = cv2.imread(str(folder.parent / "image.png"), cv2.IMREAD_GRAYSCALE)

    hist = histogram(img)
    res = equalize(img, hist)
    new_hist = histogram(res)

    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    
    fig, axes = plt.subplots(2, 2, figsize = (12, 5))
    mx = max(hist.max(), new_hist.max())
    for col, (name, pixels, counts) in enumerate([("均衡化前", img, hist), ("均衡化后", res, new_hist)]):
        axes[0, col].imshow(pixels, cmap = "gray", vmin = 0, vmax = 255)
        axes[0, col].set_title(f"{name}的灰度图")
        axes[0, col].axis("off")

        axes[1, col].bar(np.arange(256), counts, width = 1, color = "steelblue")
        axes[1, col].set_title(f"{name}的灰度直方图")
        axes[1, col].set_xlim(-1, 256)
        axes[1, col].set_ylim(0, mx * 1.05)
        axes[1, col].set_xlabel("灰度值")
        axes[1, col].set_ylabel("像素数")

    fig.savefig(folder / "equalization.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
