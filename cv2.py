import sys
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# 檔名和 OpenCV 的套件同名，先移掉自己所在的資料夾，不然會 import 到自己
sys.path = [p for p in sys.path if Path(p or ".").resolve() != BASE_DIR]

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

PIC_DIR = BASE_DIR / "cv2_pic"
TEST_IMAGE = BASE_DIR / "test_image.png"

# Sobel 的水平和垂直核
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


# 手寫卷積，邊界用 reflect
def convolve2d(image, kernel):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(image, dtype=np.float32)

    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] != 0:
                out += kernel[i, j] * padded[i:i + image.shape[0], j:j + image.shape[1]]
    return out


# 二維高斯核
def gaussian_kernel(size, sigma):
    x = np.arange(size) - size // 2
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


# 算水平和垂直梯度
def sobel_xy(gray):
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    return gx, gy


# 把梯度值壓到 0~255，方便用圖片顯示
def gray_to_8bit(image, percent=99.5):
    image = np.abs(image)
    if image.max() == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    limit = np.percentile(image, percent)
    if limit == 0:
        limit = image.max()
    return np.clip(image / limit * 255, 0, 255).astype(np.uint8)


# 第 1 題：Sobel 梯度濾波
def task_sobel(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = sobel_xy(gray)
    mag = np.hypot(gx, gy)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("原圖")
    axes[0, 1].imshow(gray_to_8bit(gx), cmap="gray")
    axes[0, 1].set_title("Sobel Gx")
    axes[1, 0].imshow(gray_to_8bit(gy), cmap="gray")
    axes[1, 0].set_title("Sobel Gy")
    axes[1, 1].imshow(gray_to_8bit(mag), cmap="gray")
    axes[1, 1].set_title("梯度幅值")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Sobel 梯度濾波")
    fig.tight_layout()
    fig.savefig(PIC_DIR / "cv2_pic_sobel.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 沿著梯度方向比較前後兩個點
def non_max_suppression(mag, angle):
    h, w = mag.shape
    result = np.zeros_like(mag)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            a = angle[y, x]
            if a < 22.5 or a >= 157.5:
                n1, n2 = mag[y, x - 1], mag[y, x + 1]
            elif a < 67.5:
                n1, n2 = mag[y + 1, x + 1], mag[y - 1, x - 1]
            elif a < 112.5:
                n1, n2 = mag[y - 1, x], mag[y + 1, x]
            else:
                n1, n2 = mag[y - 1, x + 1], mag[y + 1, x - 1]
            if mag[y, x] >= n1 and mag[y, x] >= n2:
                result[y, x] = mag[y, x]
    return result


# 強邊緣保留，弱邊緣要接到強邊緣才算
def edge_link(nms, low, high):
    strong = nms > high
    weak = (nms >= low) & ~strong
    h, w = nms.shape
    edges = np.zeros((h, w), dtype=np.uint8)
    queue = deque(zip(*np.where(strong)))

    while queue:
        y, x = queue.popleft()
        if edges[y, x]:
            continue
        edges[y, x] = 255
        for ny in range(max(0, y - 1), min(h, y + 2)):
            for nx in range(max(0, x - 1), min(w, x + 2)):
                if weak[ny, nx] and not edges[ny, nx]:
                    queue.append((ny, nx))
    return edges


# Canny：高斯模糊 → 梯度 → NMS → 雙閾值連接
def manual_canny(gray, low=20, high=80, sigma=1.4):
    blurred = convolve2d(gray, gaussian_kernel(5, sigma))
    gx, gy = sobel_xy(blurred)
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    nms = non_max_suppression(mag, angle)
    return edge_link(nms, low, high)


# 第 2 題：Canny，OpenCV 的結果只拿來對照
def task_canny(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = convolve2d(gray.astype(np.float32), gaussian_kernel(5, 1.4))
    manual = manual_canny(gray.astype(np.float32), 20, 80)
    reference = cv2.Canny(blurred.astype(np.uint8), 20, 80)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("原圖")
    axes[1].imshow(manual, cmap="gray")
    axes[1].set_title("手動 Canny")
    axes[2].imshow(reference, cmap="gray")
    axes[2].set_title("OpenCV Canny（對照）")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Canny 邊緣檢測")
    fig.tight_layout()
    fig.savefig(PIC_DIR / "cv2_pic_canny.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 3×3 鄰域內的最大值
def local_maximum(response, radius=1):
    h, w = response.shape
    padded = np.pad(response, radius, mode="constant", constant_values=-np.inf)
    result = np.ones((h, w), dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            result &= response >= padded[radius + dy:radius + dy + h,
                                       radius + dx:radius + dx + w]
    return result


# 第 3 題：Harris 角點
def task_harris(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = sobel_xy(gray)

    # 梯度的乘積，再用高斯窗做平滑
    ixx = convolve2d(gx * gx, gaussian_kernel(5, 1.0))
    iyy = convolve2d(gy * gy, gaussian_kernel(5, 1.0))
    ixy = convolve2d(gx * gy, gaussian_kernel(5, 1.0))

    k = 0.04
    response = ixx * iyy - ixy * ixy - k * (ixx + iyy) ** 2
    threshold = 0.01 * response.max()
    candidates = local_maximum(response, 1) & (response > threshold)

    # 響應大的先取，太近的角點不重複選
    ys, xs = np.where(candidates)
    scores = response[ys, xs]
    order = np.argsort(scores)[::-1]
    points = []
    min_dist = 8
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if all((y - py) ** 2 + (x - px) ** 2 >= min_dist ** 2 for py, px in points):
            points.append((y, x))

    marked = image.copy()
    for y, x in points:
        cv2.circle(marked, (x, y), 4, (0, 0, 255), 1)

    response_view = np.clip(response, 0, None)
    positive = response_view[response_view > 0]
    if positive.size:
        limit = np.percentile(positive, 99.5)
        if limit > 0:
            response_view = np.clip(response_view / limit, 0, 1) ** 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("灰階圖")
    axes[1].imshow(response_view, cmap="hot")
    axes[1].set_title("Harris 響應")
    axes[2].imshow(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"手動 Harris 角點（{len(points)} 個）")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Harris 角點檢測")
    fig.tight_layout()
    fig.savefig(PIC_DIR / "cv2_pic_harris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Harris 角點數：{len(points)}")


# 用 CDF 建立 0~255 的對照表
def histogram_equalization(gray):
    hist = np.zeros(256, dtype=np.int64)
    for i in range(256):
        hist[i] = np.count_nonzero(gray == i)

    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    total = gray.size
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        if cdf[i] >= cdf_min:
            lut[i] = int(round((cdf[i] - cdf_min) / (total - cdf_min) * 255))

    equalized = lut[gray]
    return equalized, hist, np.bincount(equalized.ravel(), minlength=256)


# 第 4 題：均衡化前後與直方圖
def task_histogram(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized, hist, eq_hist = histogram_equalization(gray)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("原圖")
    axes[0, 1].imshow(equalized, cmap="gray")
    axes[0, 1].set_title("直方圖均衡化")
    axes[1, 0].bar(range(256), hist, width=1.0)
    axes[1, 0].set_title("原圖直方圖")
    axes[1, 1].bar(range(256), eq_hist, width=1.0)
    axes[1, 1].set_title("均衡化後直方圖")
    for ax in (axes[0, 0], axes[0, 1]):
        ax.axis("off")
    fig.suptitle("手動直方圖均衡化")
    fig.tight_layout()
    fig.savefig(PIC_DIR / "cv2_pic_histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 把四張結果圖合成直向總圖
def make_overview():
    names = [
        "cv2_pic_sobel.png",
        "cv2_pic_canny.png",
        "cv2_pic_harris.png",
        "cv2_pic_histogram.png",
    ]
    images = [cv2.imread(str(PIC_DIR / name)) for name in names]
    width = 1600
    resized = []
    for image in images:
        height = round(image.shape[0] * width / image.shape[1])
        resized.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))

    gap = np.full((24, width, 3), 255, dtype=np.uint8)
    parts = []
    for image in resized:
        parts.append(image)
        parts.append(gap)
    overview = np.vstack(parts[:-1])
    cv2.imwrite(str(BASE_DIR / "cv2_pic.png"), overview)


def main():
    PIC_DIR.mkdir(exist_ok=True)
    image = cv2.imread(str(TEST_IMAGE))
    if image is None:
        raise FileNotFoundError(f"找不到圖片：{TEST_IMAGE}")

    task_sobel(image)
    task_canny(image)
    task_harris(image)
    task_histogram(image)
    make_overview()
    print("結果已存到", PIC_DIR)


if __name__ == "__main__":
    main()
