from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def read_gray():
    with Image.open(ROOT / "input.jpg") as image:
        return np.array(image.convert("L"))


def correlate(img, kernel):
    """按核原来的方向做滑动加权求和，边界用镜像填充。"""
    h, w = img.shape
    kh, kw = kernel.shape
    padding = ((kh // 2, kh // 2), (kw // 2, kw // 2))
    padded = np.pad(np.asarray(img, dtype=float), padding, mode="reflect")
    out = np.zeros((h, w), dtype=float)
    # 每次取出所有像素在同一个偏移处的邻居，乘上对应的权重。
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel(img):
    # 图像坐标向右为 x 正方向，向下为 y 正方向。求导前保留浮点精度。
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]])
    gx = correlate(img, kx)
    gy = correlate(img, kx.T)
    return gx, gy


def gaussian_blur(img, size, sigma):
    """二维高斯核可分离，先按行平滑，再按列平滑。"""
    if size < 1 or size % 2 == 0 or sigma <= 0:
        raise ValueError("高斯核边长应为正奇数，标准差应大于 0")
    x = np.arange(size) - size // 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    rows = correlate(img, g[None, :])
    return correlate(rows, g[:, None])


def main():
    img = read_gray()
    gx, gy = sobel(img)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    panels = [(img, "Input"), (np.abs(gx), "|Ix|"),
              (np.abs(gy), "|Iy|"), (mag, "Gradient magnitude")]
    for ax, (data, title) in zip(axes.flat, panels):
        ax.imshow(data, cmap="gray", vmin=0)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(ROOT / "sobelOutput.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
