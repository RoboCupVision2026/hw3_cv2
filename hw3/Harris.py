import matplotlib.pyplot as plt
import numpy as np

from Sobel import ROOT, gaussian_blur, read_gray, sobel


def harris_response(gx, gy, size, k=0.04):
    # 窗口半径取两个标准差。先对梯度做乘积，再在窗口内加权平均。
    sigma = (size - 1) / 4
    sxx = gaussian_blur(gx * gx, size, sigma)
    syy = gaussian_blur(gy * gy, size, sigma)
    sxy = gaussian_blur(gx * gy, size, sigma)

    # M 的两个对角元素是 sxx、syy，两个非对角元素都是 sxy。
    det = sxx * syy - sxy ** 2
    trace = sxx + syy
    return det - k * trace ** 2


def find_corners(response, threshold):
    """在超过阈值的候选点中，保留 5×5 邻域内的局部最大值。"""
    padded = np.pad(response, 2, constant_values=-np.inf)
    corners = np.zeros_like(response, dtype=bool)
    for y, x in np.argwhere(response > threshold):
        window = padded[y:y + 5, x:x + 5]
        # 中心在展开后的正中间。若最大值并列，只取最先出现的点。
        if np.argmax(window) == window.size // 2:
            corners[y, x] = True
    return corners


def main():
    img = read_gray()
    blur = gaussian_blur(img, size=3, sigma=0.8)
    gx, gy = sobel(blur)

    # 固定输入、梯度和阈值，仅改变累加梯度乘积的高斯窗口。
    responses = {size: harris_response(gx, gy, size) for size in (3, 5, 9, 15)}
    threshold = 0.01 * responses[5].max()
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    for ax, (size, response) in zip(axes.flat, responses.items()):
        corners = find_corners(response, threshold)
        y, x = np.nonzero(corners)
        print(f"{size}x{size} 检出 {len(x)} 个角点")
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.scatter(x, y, s=12, facecolors="none", edgecolors="red", linewidths=1)
        ax.set_title(f"{size} x {size} window  ({len(x)} corners)")
        ax.axis("off")
    fig.savefig(ROOT / "harrisOutput.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
