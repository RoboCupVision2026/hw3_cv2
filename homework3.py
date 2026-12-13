import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise ValueError()


def task1_sobel(img):
    kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    grad_x = cv2.filter2D(img, cv2.CV_64F, kernel_x)
    grad_y = cv2.filter2D(img, cv2.CV_64F, kernel_y)

    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    grad_mag = np.uint8(255 * grad_mag / grad_mag.max())
    return grad_x, grad_y, grad_mag


def task2_canny(img):
    blur = cv2.GaussianBlur(img, (5, 5), 1.4)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.arctan2(gy, gx) * 180 / np.pi

    nms = np.zeros_like(mag, dtype=np.uint8)
    angle[angle < 0] += 180

    for i in range(1, mag.shape[0] - 1):
        for j in range(1, mag.shape[1] - 1):
            q, r = 255, 255
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q, r = mag[i, j + 1], mag[i, j - 1]
            elif 22.5 <= angle[i, j] < 67.5:
                q, r = mag[i + 1, j - 1], mag[i - 1, j + 1]
            elif 67.5 <= angle[i, j] < 112.5:
                q, r = mag[i + 1, j], mag[i - 1, j]
            elif 112.5 <= angle[i, j] < 157.5:
                q, r = mag[i - 1, j - 1], mag[i + 1, j + 1]
            if mag[i, j] >= q and mag[i, j] >= r:
                nms[i, j] = mag[i, j]

    high = 0.2 * nms.max()
    low = 0.1 * nms.max()
    edge = np.zeros_like(nms)
    strong_i, strong_j = np.where(nms >= high)
    weak_i, weak_j = np.where((nms >= low) & (nms < high))
    edge[strong_i, strong_j] = 255
    edge[weak_i, weak_j] = 128

    return mag, nms, edge


def task3_harris(img, k=0.04, block_size=3):
    gray = np.float32(img)
    Ix = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    Ixx, Iyy, Ixy = Ix ** 2, Iy ** 2, Ix * Iy
    Sxx = cv2.GaussianBlur(Ixx, (block_size, block_size), 1.0)
    Syy = cv2.GaussianBlur(Iyy, (block_size, block_size), 1.0)
    Sxy = cv2.GaussianBlur(Ixy, (block_size, block_size), 1.0)
    det = Sxx * Syy - Sxy ** 2
    trace = Sxx + Syy
    R = det - k * (trace ** 2)
    R[R < 0.01 * R.max()] = 0
    corners = cv2.dilate(R, None)
    img_corners = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img_corners[corners > 0] = [0, 0, 255]  # 红点标记
    return R, img_corners


def task4_histeq(img):
    hist, bins = np.histogram(img.flatten(), bins=256, range=[0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * 255 / cdf[-1]
    eq_img = np.interp(img.flatten(), bins[:-1], cdf_normalized).reshape(img.shape)
    return np.uint8(eq_img)


def visualize():
    gx, gy, sobel_mag = task1_sobel(img)
    canny_mag, canny_nms, canny_edge = task2_canny(img)
    harris_R, harris_img = task3_harris(img, block_size=3)
    eq_img = task4_histeq(img)

    titles = ['Original', 'Sobel Mag', 'Canny Mag', 'Canny NMS', 'Canny Edge', 'Harris', 'Hist Eq']
    images = [img, sobel_mag, canny_mag, canny_nms, canny_edge, harris_img, eq_img]

    plt.figure(figsize=(15, 10))
    for i in range(len(images)):
        plt.subplot(2, 4, i + 1)
        cmap = 'gray' if i != 5 else None
        plt.imshow(images[i], cmap=cmap)
        plt.title(titles[i], fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('result_visualization.png')
    plt.show()


if __name__ == "__main__":
    visualize()
    print("作业运行完成，结果已保存")