import pathlib as pl
import cv2
import matplotlib.pyplot as plt
import numpy as np

def non_max_suppression(ig, ang):
    hgt, wid = ig.shape
    res = np.zeros_like(ig)
    for i in range(1, hgt - 1):
        for j in range(1, wid - 1):
            deg = ang[i, j]  # 沿梯度方向比较
            if deg < 22.5 or deg >= 157.5:
                b4, af = ig[i, j - 1], ig[i, j + 1]
            elif deg < 67.5:
                b4, af = ig[i - 1, j - 1], ig[i + 1, j + 1]
            elif deg < 112.5:
                b4, af = ig[i - 1, j], ig[i + 1, j]
            else:
                b4, af = ig[i - 1, j + 1], ig[i + 1, j - 1]

            if ig[i, j] > b4 and ig[i, j] >= af:
                res[i, j] = ig[i, j]
    return res

def link_edges(labels):
    edges = labels.copy()
    hgt, wid = edges.shape
    stack = np.argwhere(edges == 255).tolist()  # 强边缘入栈
    while stack:
        i, j = stack.pop()
        for y in range(max(0, i - 1), min(hgt, i + 2)):
            for x in range(max(0, j - 1), min(wid, j + 2)):
                if edges[y, x] == 128:
                    edges[y, x] = 255
                    stack.append((y, x))

    edges[edges == 128] = 0
    return edges

def canny(img, low, high):
    smooth = cv2.GaussianBlur(img.astype(float), (5, 5), 1.2)
    xx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize = 3)
    yy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize = 3)
    ig = np.hypot(xx, yy)
    ang = np.degrees(np.arctan2(yy, xx)) % 180

    thin = non_max_suppression(ig, ang)
    labels = np.zeros(img.shape, dtype = np.uint8)
    labels[thin >= low] = 128  # 弱
    labels[thin >= high] = 255  # 强
    edges = link_edges(labels)
    return smooth, ig, ang, thin, labels, edges

def main():
    folder = pl.Path(__file__).resolve().parent
    img = cv2.imread(str(folder.parent / "image.png"), cv2.IMREAD_GRAYSCALE)
    
    low, high = 30, 80
    _, ig, _, thin, _, edges = canny(img, low, high)

    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    
    fig, axes = plt.subplots(1, 3)
    res = [("梯度幅值", ig, ig.max()),
           ("非极大值抑制", thin, ig.max()),
           ("边缘连接结果", edges, 255)]
    for ax, (name, pixels, high_value) in zip(axes, res):
        ax.imshow(pixels, cmap = "gray", vmin = 0, vmax = high_value, interpolation = "nearest")
        ax.set_title(name)
        ax.axis("off")

    fig.savefig(folder / "canny.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
