import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from Sobel import ROOT, read_gray


def histogram(img):
    hist = np.zeros(256, dtype=np.int64)
    for pixel in img.ravel():
        hist[pixel] += 1
    return hist


def equalize(img):
    hist = histogram(img)
    # 用前缀和计算每个灰度级的累积概率，再映射到 0~255。
    lut = np.zeros(256, dtype=np.uint8)
    total = 0
    for i in range(256):
        total += hist[i]
        cdf = total / img.size
        lut[i] = round(255 * cdf)
    out = lut[img]
    return out, hist, histogram(out)


def main():
    img = read_gray()
    out, before, after = equalize(img)
    print(f"均衡化前后的直方图峰值分别在灰度 {before.argmax()} 和 {after.argmax()}，"
          f"对应 {before.max()} 和 {after.max()} 个像素")
    Image.fromarray(out).save(ROOT / "out.jpg")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for ax, data, title in zip(axes[0], [img, out], ["Input", "Equalized"]):
        ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    # 两张直方图使用同一组坐标范围，直接画上面统计出的像素数。
    for ax, hist, title in zip(axes[1], [before, after], ["Before", "After"]):
        ax.bar(range(256), hist, width=1, color="black")
        ax.set(xlim=(-0.5, 255.5), ylim=(0, 1.05 * max(before.max(), after.max())),
               xlabel="Gray level", ylabel="Pixels", title=title)
    fig.savefig(ROOT / "zhifangtu.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
