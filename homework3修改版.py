import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise ValueError()


def conv2d(src, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    pad = np.pad(src.astype(np.float64), ((ph, ph), (pw, pw)), mode='constant')
    out = np.zeros_like(src, dtype=np.float64)
    h, w = src.shape
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(pad[i:i + kh, j:j + kw] * kernel)
    return out


def gauss_kernel(size=(5, 5), sigma=1.4):
    ky, kx = size
    y = np.arange(ky) - ky // 2
    x = np.arange(kx) - kx // 2
    yy, xx = np.meshgrid(y, x, indexing='ij')
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def task1_sobel(img):
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    grad_x = conv2d(img, kernel_x)
    grad_y = conv2d(img, kernel_y)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    if grad_mag.max() > 0:
        grad_mag = np.uint8(255 * grad_mag / grad_mag.max())
    return grad_x, grad_y, grad_mag


def task2_canny(img):
    blur = conv2d(img, gauss_kernel((5, 5), 1.4))
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = conv2d(blur, kx)
    gy = conv2d(blur, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.arctan2(gy, gx) * 180.0 / np.pi
    angle[angle < 0] += 180

    nms = np.zeros_like(mag)
    h, w = mag.shape
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            a = angle[i, j]
            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                q, r = mag[i, j + 1], mag[i, j - 1]
            elif 22.5 <= a < 67.5:
                q, r = mag[i + 1, j - 1], mag[i - 1, j + 1]
            elif 67.5 <= a < 112.5:
                q, r = mag[i + 1, j], mag[i - 1, j]
            else:
                q, r = mag[i - 1, j - 1], mag[i + 1, j + 1]
            if mag[i, j] >= q and mag[i, j] >= r:
                nms[i, j] = mag[i, j]
    if nms.max() == 0:
        if mag.max() > 0:
            mag = np.uint8(255 * mag / mag.max())
        return mag, np.uint8(nms), np.zeros_like(nms, dtype=np.uint8)

    high = 0.2 * nms.max()
    low = 0.1 * nms.max()
    edge = np.zeros_like(nms, dtype=np.uint8)
    strong = nms >= high
    weak = (nms >= low) & (nms < high)
    edge[strong] = 255
    edge[weak] = 128
    changed = True
    while changed:
        changed = False
        idx = np.where(edge == 128)
        for i, j in zip(idx[0], idx[1]):
            if 0 < i < h - 1 and 0 < j < w - 1:
                if np.any(edge[i - 1:i + 2, j - 1:j + 2] == 255):
                    edge[i, j] = 255
                    changed = True
    edge[edge == 128] = 0

    if mag.max() > 0:
        mag = np.uint8(255 * mag / mag.max())
        nms = np.uint8(255 * nms / nms.max())
    return mag, nms, edge


def task3_harris(img, k=0.04, block_size=3):
    gray = img.astype(np.float64)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    Ix = conv2d(gray, kx)
    Iy = conv2d(gray, ky)
    Ixx, Iyy, Ixy = Ix * Ix, Iy * Iy, Ix * Iy
    gw = gauss_kernel((block_size, block_size), 1.0)
    Sxx = conv2d(Ixx, gw)
    Syy = conv2d(Iyy, gw)
    Sxy = conv2d(Ixy, gw)
    det = Sxx * Syy - Sxy ** 2
    trace = Sxx + Syy
    R = det - k * (trace ** 2)
    h, w = R.shape
    thresh = 0.01 * R.max()
    local_max = np.zeros_like(R, dtype=bool)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if R[i, j] == np.max(R[i - 1:i + 2, j - 1:j + 2]):
                local_max[i, j] = True
    corners = (R > thresh) & local_max
    img_corners = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img_corners[corners] = [0, 0, 255]
    return R, img_corners


def task4_histeq(img):
    hist, bins = np.histogram(img.flatten(), bins=256, range=[0, 256])
    cdf = hist.cumsum()
    cdf_norm = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
    eq = np.interp(img.flatten(), bins[:-1], cdf_norm).reshape(img.shape)
    return np.uint8(eq)


def visualize():
    gx, gy, sobel_mag = task1_sobel(img)
    canny_mag, canny_nms, canny_edge = task2_canny(img)
    harris_R, harris_img = task3_harris(img)
    eq_img = task4_histeq(img)
    titles = ['Original', 'Sobel Mag', 'Canny Mag', 'Canny NMS',
              'Canny Edge', 'Harris', 'Hist Eq']
    images = [img, sobel_mag, canny_mag, canny_nms, canny_edge, harris_img, eq_img]
    plt.figure(figsize=(15, 10))
    for i in range(len(images)):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i], cmap=(None if i == 5 else 'gray'))
        plt.title(titles[i], fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('result_visualization.png')
    plt.show()


if __name__ == "__main__":
    visualize()