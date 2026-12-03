import pathlib as pl
import cv2
import matplotlib.pyplot as plt
import numpy as np

def harris_response(xx, yy, siz):
    a = cv2.GaussianBlur(xx ** 2, (siz, siz), 2.5)
    b = cv2.GaussianBlur(xx * yy, (siz, siz), 2.5)
    c = cv2.GaussianBlur(yy ** 2, (siz, siz), 2.5)
    det = a * c - b ** 2
    trace = a + c
    return det - 0.04 * trace ** 2  # harris响应

def find_corners(rp, th):
    hgt, wid = rp.shape
    corners = np.zeros((hgt, wid), dtype = bool)
    rad = 3
    for i in range(rad, hgt - rad):
        for j in range(rad, wid - rad):
            if rp[i, j] <= th:
                continue
            now = rp[i - rad:i + rad + 1, j - rad:j + rad + 1]
            if now.argmax() == now.size // 2:  # 峰值在窗口中心
                corners[i, j] = True
    return corners

def main():
    folder = pl.Path(__file__).resolve().parent
    img = cv2.imread(str(folder.parent / "image.png"), cv2.IMREAD_GRAYSCALE)

    smooth = cv2.GaussianBlur(img.astype(float), (3, 3), 0.8)
    xx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    yy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    sizes = [3, 7, 13]
    rps = [harris_response(xx, yy, siz) for siz in sizes]
    peak = rps[1].max() 
    th = 0.01 * peak  # 共用阈值
    
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    
    fig, axes = plt.subplots(
        2, 3, subplot_kw={"xticks": [], "yticks": [], "frame_on": False}
    )
    for col, (size, rp) in enumerate(zip(sizes, rps)):
        cor = find_corners(rp, th)
        rows, cols = np.where(cor)
        axes[0, col].imshow(rp, cmap = "inferno", vmin = 0, vmax = 0.1 * peak)
        axes[0, col].set_title(f"{size}*{size} 窗口响应")
        axes[1, col].imshow(img, cmap = "gray", vmin = 0, vmax = 255)
        axes[1, col].plot(cols, rows, "r.", markersize=3)
        axes[1, col].set_title(f"检测到 {len(rows)} 个角点")

    fig.savefig(folder / "harris.png")
    plt.close(fig)

if __name__ == "__main__":
    main()
