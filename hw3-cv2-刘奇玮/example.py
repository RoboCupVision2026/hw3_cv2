import argparse
from collections import deque

import cv2
import matplotlib.pyplot as plt
import numpy as np


def gaussian_filter(gray, sigma):
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)


def gradient(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    direction = np.degrees(np.arctan2(gy, gx))
    return magnitude, direction


def non_maximum_suppression(magnitude, direction):
    height, width = magnitude.shape
    nms = np.zeros((height, width), dtype=np.float64)
    angle = direction % 180

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            q = r = 0.0

            # 0 degrees: left and right
            if (0 <= angle[y, x] < 22.5) or (157.5 <= angle[y, x] <= 180):
                q = magnitude[y, x - 1]
                r = magnitude[y, x + 1]
            # 45 degrees: upper-right and lower-left
            elif 22.5 <= angle[y, x] < 67.5:
                q = magnitude[y - 1, x + 1]
                r = magnitude[y + 1, x - 1]
            # 90 degrees: up and down
            elif 67.5 <= angle[y, x] < 112.5:
                q = magnitude[y - 1, x]
                r = magnitude[y + 1, x]
            # 135 degrees: upper-left and lower-right
            else:
                q = magnitude[y - 1, x - 1]
                r = magnitude[y + 1, x + 1]

            if magnitude[y, x] >= q and magnitude[y, x] >= r:
                nms[y, x] = magnitude[y, x]

    if nms.max() > 0:
        nms = nms / nms.max() * 255.0
    return nms


def double_threshold(nms, low_ratio, high_ratio):
    high = nms.max() * high_ratio
    low = nms.max() * low_ratio

    strong = nms >= high
    weak = (nms >= low) & ~strong
    result = np.zeros(nms.shape, dtype=np.uint8)
    result[strong] = 255
    result[weak] = 75
    return result


def hysteresis_connect(edges):
    result = edges.copy()
    height, width = result.shape
    queue = deque([(y, x) for y in range(height) for x in range(width)
                   if result[y, x] == 255])

    while queue:
        y, x = queue.popleft()
        for ny in range(max(0, y - 1), min(height, y + 2)):
            for nx in range(max(0, x - 1), min(width, x + 2)):
                if result[ny, nx] == 75:
                    result[ny, nx] = 255
                    queue.append((ny, nx))

    result[result != 255] = 0
    return result


def normalize_for_display(value):
    if value.max() == value.min():
        return np.zeros_like(value, dtype=np.uint8)
    value = (value - value.min()) / (value.max() - value.min()) * 255
    return value.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Canny edge detection steps")
    parser.add_argument("image", help="input image path")
    parser.add_argument("--sigma", type=float, default=1.4)
    parser.add_argument("--low", type=float, default=0.05)
    parser.add_argument("--high", type=float, default=0.15)
    parser.add_argument("--output", default="canny_steps.png",
                        help="output image path")
    parser.add_argument("--no-show", action="store_true",
                        help="save the result without opening a window")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError("Cannot read image: " + args.image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = gaussian_filter(gray, args.sigma)
    magnitude, direction = gradient(blurred)
    nms = non_maximum_suppression(magnitude, direction)
    thresholded = double_threshold(nms, args.low, args.high)
    edges = hysteresis_connect(thresholded)

    images = [
        (blurred, "Gaussian filtering"),
        (normalize_for_display(magnitude), "Gradient magnitude"),
        (nms, "Non-Maximum Suppression"),
        (edges, "Connected edges"),
    ]
    fig, axes = plt.subplots(1, len(images), figsize=(16, 4))
    for axis, (result, title) in zip(axes, images):
        axis.imshow(result, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()