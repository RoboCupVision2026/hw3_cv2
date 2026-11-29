import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import gaussian_filter


def manual_harris_corner_detection(image, k=0.04, threshold=0.01, window_size=3):

    
    blurred = gaussian_filter(image.astype(np.float32), sigma=0.8)

    
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    Ix = ndimage.convolve(blurred, sobel_x)
    Iy = ndimage.convolve(blurred, sobel_y)

    Ixx = Ix * Ix
    Ixy = Ix * Iy
    Iyy = Iy * Iy

    sigma = 1.0
    Sxx = gaussian_filter(Ixx, sigma)
    Sxy = gaussian_filter(Ixy, sigma)
    Syy = gaussian_filter(Iyy, sigma)

    #计算 Harris 响应
    det_M = Sxx * Syy - Sxy * Sxy
    trace_M = Sxx + Syy
    harris_response = det_M - k * trace_M**2

    #阈值筛选
    threshold_value = threshold * harris_response.max()
    local_maxima = harris_response.copy()
    local_maxima[harris_response < threshold_value] = 0

# NumPy 布尔索引：条件对数组逐元素判断，生成 True/False 布尔数组。
# 数组[条件]：读取 True 对应位置的元素。
# 数组[条件] = 值：修改 True 对应的位置。
    
    #NMS
    corners = []
    h, w = image.shape

    for i in range(window_size, h - window_size):
        for j in range(window_size, w - window_size):
            if local_maxima[i, j] > 0:
                local_region = harris_response[
                    i - window_size:i + window_size + 1,
                    j - window_size:j + window_size + 1
                ]

                if harris_response[i, j] == local_region.max():
                    corners.append((j, i))

    return {
        "Ix": Ix,
        "Iy": Iy,
        "Sxx": Sxx,
        "Sxy": Sxy,
        "Syy": Syy,
        "det_M": det_M,
        "harris_response": harris_response,
        "corners": corners
    }


def draw_corners(image, corners):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for x, y in corners:
        cv2.circle(result, (x, y), 2, (0, 0, 255), -1)

    return result


if __name__ == "__main__":
    image = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

    harris_results = manual_harris_corner_detection(image)
    marked = draw_corners(image, harris_results["corners"])

    cv2.imwrite("harris_result.png", marked)

    pictures = [
        ("Original", image, "gray"),
        ("Gradient Ix", harris_results["Ix"], "gray"),
        ("Gradient Iy", harris_results["Iy"], "gray"),
        ("Sxx", harris_results["Sxx"], "hot"),
        ("Sxy", harris_results["Sxy"], "hot"),
        ("Syy", harris_results["Syy"], "hot"),
        ("det(M)", harris_results["det_M"], "hot"),
        ("Harris response", harris_results["harris_response"], "hot"),
        (
            f"Corners: {len(harris_results['corners'])}",
            cv2.cvtColor(marked, cv2.COLOR_BGR2RGB),
            None
        )
    ]

    plt.figure()

    for index in range(len(pictures)):
        name, picture, color_map = pictures[index]

        plt.subplot(3, 3, index + 1)
        plt.imshow(picture, cmap=color_map)
        plt.title(name, fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("harris_steps.png", dpi=150)

    # 对比不同 NMS 邻域大小，每次都使用完整原图
    window_sizes = [1, 3, 5]

    plt.figure()

    for index in range(len(window_sizes)):
        window_size = window_sizes[index]

        if window_size == 3:
            results = harris_results
        else:
            results = manual_harris_corner_detection(
                image, window_size=window_size
            )

        comparison = draw_corners(image, results["corners"])
        side_length = 2 * window_size + 1

        plt.subplot(1, 3, index + 1)
        plt.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
        plt.title(
            f"NMS {side_length}x{side_length}\n"
            f"{len(results['corners'])} corners",
            fontsize=9
        )
        plt.axis("off")

        print(
            f"NMS邻域：{side_length}×{side_length}，"
            f"角点数量：{len(results['corners'])}"
        )

    plt.tight_layout()
    plt.savefig("harris_windows.png", dpi=150)
    plt.show()