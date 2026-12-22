import matplotlib.pyplot as plt
import numpy as np

from Sobel import ROOT, gaussian_blur, read_gray, sobel


def non_max_suppression(mag, angle):
    """把梯度方向分成四档，只和该方向的两个邻居比较。"""
    direction = ((angle % 180 + 22.5) // 45).astype(int) % 4
    m = np.pad(mag, 1)
    # y 向下增大，所以 45° 比较左上和右下，135° 比较右上和左下。
    neighbors = [
        (m[1:-1, :-2], m[1:-1, 2:]),  # 0°
        (m[:-2, :-2], m[2:, 2:]),      # 45°
        (m[:-2, 1:-1], m[2:, 1:-1]),  # 90°
        (m[:-2, 2:], m[2:, :-2]),     # 135°
    ]
    keep = np.zeros_like(mag, dtype=bool)
    for i, (before, after) in enumerate(neighbors):
        # 两个相邻像素等高时只留一侧，避免整条边都被抹掉。
        keep |= (direction == i) & (mag > before) & (mag >= after)
    return np.where(keep, mag, 0)


def hysteresis(strong, weak):
    """从所有强边缘出发，沿八邻域连续搜索弱边缘。"""
    edges = strong.copy()
    stack = np.argwhere(strong).tolist()
    h, w = edges.shape
    while stack:
        y, x = stack.pop()
        for i in range(max(0, y - 1), min(h, y + 2)):
            for j in range(max(0, x - 1), min(w, x + 2)):
                if weak[i, j] and not edges[i, j]:
                    edges[i, j] = True
                    stack.append((i, j))
    return edges


def canny(img, low=20, high=60):
    blur = gaussian_blur(img, size=5, sigma=1.4)
    gx, gy = sobel(blur)
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx))
    # 把幅值归一化到 0~255，纯色图不放大浮点误差。
    peak = mag.max()
    if peak > 1e-10:
        mag = mag * (255 / peak)
    else:
        mag.fill(0)

    nms = non_max_suppression(mag, angle)
    strong = nms >= high
    weak = (nms >= low) & (nms < high)
    edges = hysteresis(strong, weak)
    return blur, mag, nms, strong, weak, edges


def main():
    img = read_gray()
    low, high = 20, 60
    blur, mag, nms, strong, weak, edges = canny(img, low, high)
    print(f"强边缘 {strong.sum()} 个像素，连接后补回 {(edges & weak).sum()} 个，"
          f"最终保留 {edges.sum()} 个")

    # 白色为强边缘，灰色为还没有判断是否连通的弱边缘。
    levels = np.where(strong, 255, np.where(weak, 100, 0))
    panels = [(img, "Input"), (blur, "Gaussian blur"), (mag, "Gradient magnitude"),
              (nms, "Non-maximum suppression"), (levels, f"Double threshold ({low}, {high})"),
              (edges * 255, "Edge tracking")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    for ax, (data, title) in zip(axes.flat, panels):
        ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(ROOT / "canny.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
