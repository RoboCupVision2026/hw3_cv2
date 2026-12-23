# 姓名：朱大为
import numpy as np
import cv2
import matplotlib.pyplot as plt


def harris_detect(gray, window_size=3, alpha=0.04, threshold_ratio=0.01):
    # 用小方差高斯滤波器对图像滤波，抑制噪声
    blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=1.0)

    # 用 Sobel 一阶差分算子计算 Ix、Iy
    Ix = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

    # 计算梯度的平方和交叉乘积
    Ix2 = Ix * Ix
    Iy2 = Iy * Iy
    IxIy = Ix * Iy

    # 分别对三幅图进行高斯滤波
    A = cv2.GaussianBlur(Ix2, (window_size, window_size), sigmaX=1.0)
    B = cv2.GaussianBlur(IxIy, (window_size, window_size), sigmaX=1.0)
    C = cv2.GaussianBlur(Iy2, (window_size, window_size), sigmaX=1.0)

    # 计算 Harris 响应 R
    det_M = A * C - B * B
    trace_M = A + C
    R = det_M - alpha * trace_M * trace_M

    return R, select_corners(R, threshold_ratio)


def select_corners(R, threshold_ratio=0.01):
    # 两种实现使用同一阈值比例和 5×5 邻域。
    corners = np.zeros(R.shape, dtype=bool)
    R_max = R.max()
    if R_max <= 0:
        return corners

    candidates = R > threshold_ratio * R_max
    H, W = R.shape
    nms_radius = 2

    for y, x in np.argwhere(candidates):
        # 确定局部邻域，同时避免越过图像边界
        y1 = max(0, y - nms_radius)
        y2 = min(H, y + nms_radius + 1)
        x1 = max(0, x - nms_radius)
        x2 = min(W, x + nms_radius + 1)

        local_max = R[y1:y2, x1:x2].max()

        # 相邻位置响应并列最大时，只标出第一个。
        if R[y, x] == local_max and not corners[y1:y2, x1:x2].any():
            corners[y, x] = True

    return corners


def draw_corners(gray, corners):
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for y, x in np.argwhere(corners):
        # OpenCV 的坐标参数为 (x, y)
        cv2.circle(result, (x, y), 6, (0, 0, 255), 2)

    # 转成 RGB，供 Matplotlib 正确显示
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


gray = cv2.imread('harris.jpg', cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise FileNotFoundError("无法读取 harris.jpg")

# 比较不同大小的高斯窗口
R3, corners3 = harris_detect(gray, window_size=3)
R5, corners5 = harris_detect(gray, window_size=5)
R7, corners7 = harris_detect(gray, window_size=7)

result3 = draw_corners(gray, corners3)
result5 = draw_corners(gray, corners5)
result7 = draw_corners(gray, corners7)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].imshow(result3)
axes[0].set_title(f'3×3 window | {corners3.sum()} corners')
axes[0].axis('off')

axes[1].imshow(result5)
axes[1].set_title(f'5×5 window | {corners5.sum()} corners')
axes[1].axis('off')

axes[2].imshow(result7)
axes[2].set_title(f'7×7 window | {corners7.sum()} corners')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('harris_window_comparison.png', dpi=150, bbox_inches='tight')

# 对照时统一预平滑、响应阈值比例和非极大值抑制。
blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=1.0)
R_cv = cv2.cornerHarris(np.float32(blur), 3, 3, 0.04)
cv_corners = select_corners(R_cv)
cv_result = draw_corners(gray, cv_corners)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].imshow(result3)
axes[0].set_title(f'Manual Harris | {corners3.sum()} corners')
axes[1].imshow(cv_result)
axes[1].set_title(f'OpenCV Harris | {cv_corners.sum()} corners')
axes[0].axis('off')
axes[1].axis('off')
plt.tight_layout()
plt.savefig('harris_opencv.png', dpi=150, bbox_inches='tight')
plt.show()
