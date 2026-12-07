# 作业3 第3题：手动实现 Harris 角点检测
# 思路：求梯度 -> 算结构张量（Ix^2, IxIy, Iy^2 加高斯权重）
#       -> 算响应 R = det - k * trace^2 -> 阈值 + 局部极大值 -> 标出角点

import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import gaussian_filter

# 画图要显示中文（Windows 一般是 SimHei，Linux 用后面的字体兜底）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读图
img = cv2.imread('test.jpg')

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
r = max(3, gray.shape[1] // 300)      # 图大一点，画的圈就大一点


def harris(gray_in, k=0.04, alpha=0.01, win=3):
    """手动版 Harris 角点检测，返回响应图和角点坐标"""
    # 这个 gray_in 是 uint8 灰度图，先转成 float32，避免卷积溢出
    g = gray_in.astype(np.float32)

    # 1. Sobel 求 x、y 方向的梯度
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    ix = ndimage.convolve(g, kx)
    iy = ndimage.convolve(g, ky)

    # 2. 结构张量要用的三个乘积
    ixx = ix * ix
    ixy = ix * iy
    iyy = iy * iy

    # 3. 高斯加权，相当于在一个窗口里把附近的梯度加起来
    sxx = gaussian_filter(ixx, 1.0)
    sxy = gaussian_filter(ixy, 1.0)
    syy = gaussian_filter(iyy, 1.0)

    # 4. Harris 响应 R = det(M) - k * trace(M)^2
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    R = det - k * (tr ** 2)

    # 5. 阈值用最大值的百分比，因为不同图片 R 的数值差别很大
    th = alpha * R.max()
    R2 = R.copy()
    R2[R2 < th] = 0

    # 6. 局部极大值，窗口里最大的那个点才算角点（不然一个角会被标一堆点）
    corners = []
    h, w = R2.shape
    for i in range(win, h - win):
        for j in range(win, w - win):
            if R2[i, j] > 0:
                if R2[i, j] == R2[i - win:i + win + 1, j - win:j + win + 1].max():
                    corners.append((j, i))       # 存成 (x, y)

    return {'ix': ix, 'iy': iy, 'ixx': ixx, 'ixy': ixy, 'iyy': iyy,
            'sxx': sxx, 'sxy': sxy, 'syy': syy,
            'det': det, 'tr': tr, 'R': R, 'th': th, 'corners': corners}


t0 = time.time()
res = harris(gray)
t1 = time.time()

print("手写 Harris 用时: %.1f ms" % ((t1 - t0) * 1000))
print("响应范围: [%.4e, %.4e]" % (res['R'].min(), res['R'].max()))
print("阈值(最大值的 1%%): %.4e" % res['th'])
print("检测到角点: %d 个" % len(res['corners']))

# 把中间结果画出来，3x3 九宫格
fig, axes = plt.subplots(3, 3, figsize=(18, 15))

axes[0, 0].imshow(gray, cmap='gray')
axes[0, 0].set_title('原图（灰度）', fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow(res['ix'], cmap='gray')
axes[0, 1].set_title('Ix（横向梯度）', fontsize=14)
axes[0, 1].axis('off')

axes[0, 2].imshow(res['iy'], cmap='gray')
axes[0, 2].set_title('Iy（纵向梯度）', fontsize=14)
axes[0, 2].axis('off')

axes[1, 0].imshow(res['sxx'], cmap='hot')
axes[1, 0].set_title('结构张量 Sxx', fontsize=14)
axes[1, 0].axis('off')

axes[1, 1].imshow(res['sxy'], cmap='hot')
axes[1, 1].set_title('结构张量 Sxy', fontsize=14)
axes[1, 1].axis('off')

axes[1, 2].imshow(res['syy'], cmap='hot')
axes[1, 2].set_title('结构张量 Syy', fontsize=14)
axes[1, 2].axis('off')

axes[2, 0].imshow(res['det'], cmap='hot')
axes[2, 0].set_title('行列式 det(M)', fontsize=14)
axes[2, 0].axis('off')

axes[2, 1].imshow(res['R'], cmap='hot')
axes[2, 1].set_title('Harris 响应 R', fontsize=14)
axes[2, 1].axis('off')

# 最后一张图标出角点
img_show = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
for (x, y) in res['corners']:
    # cv2.circle() 画圆，参数：图像，圆心坐标，半径，颜色，线宽
    cv2.circle(img_show, (x, y), r, (255, 0, 0), 1)
axes[2, 2].imshow(img_show)
axes[2, 2].set_title('检测到的角点（%d 个）' % len(res['corners']), fontsize=14)
axes[2, 2].axis('off')

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/q3_harris_steps.png', dpi=150, bbox_inches='tight')
plt.show()

# 和 OpenCV 的 cornerHarris / goodFeaturesToTrack 对比
harris_cv = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)

# 这里的阈值和上面手写的 alpha=0.01 差不多，都是最大值的 1%
img_manual = img_rgb.copy()
for (x, y) in res['corners']:
    cv2.circle(img_manual, (x, y), r, (255, 0, 0), -1)

img_cv = img_rgb.copy()
# 这里的阈值和上面手写的 alpha=0.01 差不多，都是最大值的 1%
ys, xs = np.where(harris_cv > 0.01 * harris_cv.max())
for y, x in zip(ys, xs):
    cv2.circle(img_cv, (x, y), r, (255, 0, 0), -1)

# goodFeaturesToTrack 是 OpenCV 提供的一个函数，用于检测图像中的角点。它使用 Shi-Tomasi 算法来选择角点。参数说明：
# gray: 输入的灰度图像。
# 100: 要检测的角点的最大数量。
# 0.01: 角点质量水平，表示角点的最小特征值与最大特征值的比率。较高的值会导致更少的角点被检测到。
# 10: 最小距离，表示检测到的角点之间的最小欧氏距离。较大的值会导致角点之间的间距更大，从而减少角点的数量。
corners_good = cv2.goodFeaturesToTrack(gray, 100, 0.01, 10)
img_good = img_rgb.copy()
# 如果 corners_good 不为空，就在图像上画出角点
if corners_good is not None:
    for c in np.int32(corners_good):
        x, y = c.ravel()
        cv2.circle(img_good, (x, y), r, (0, 255, 0), -1)

print("\n=== 和 OpenCV 对比 ===")
print("手写角点数:", len(res['corners']))
print("cornerHarris 最大响应: %.4f" % harris_cv.max())
print("cornerHarris 阈值后角点数:", np.sum(harris_cv > 0.01 * harris_cv.max()))
print("goodFeaturesToTrack 角点数:", 0 if corners_good is None else len(corners_good))

# 改 k 和 blockSize 看看结果怎么变
harris_k_low = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.02)
harris_k_high = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.08)
harris_block_large = cv2.cornerHarris(gray, blockSize=5, ksize=3, k=0.04)

print("\n=== 参数影响（OpenCV 的最大响应）===")
print("k=0.02:", "%.4f" % harris_k_low.max())
print("k=0.04:", "%.4f" % harris_cv.max())
print("k=0.08:", "%.4f" % harris_k_high.max())
print("blockSize=5:", "%.4f" % harris_block_large.max())

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

axes[0, 0].imshow(img_manual)
axes[0, 0].set_title('手写实现（%d 个角点）' % len(res['corners']), fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow(img_cv)
axes[0, 1].set_title('OpenCV cornerHarris', fontsize=14)
axes[0, 1].axis('off')

axes[0, 2].imshow(img_good)
axes[0, 2].set_title('goodFeaturesToTrack', fontsize=14)
axes[0, 2].axis('off')

axes[1, 0].imshow(harris_k_low, cmap='hot')
axes[1, 0].set_title('Harris k=0.02', fontsize=14)
axes[1, 0].axis('off')

axes[1, 1].imshow(harris_k_high, cmap='hot')
axes[1, 1].set_title('Harris k=0.08', fontsize=14)
axes[1, 1].axis('off')

axes[1, 2].imshow(harris_block_large, cmap='hot')
axes[1, 2].set_title('Harris blockSize=5', fontsize=14)
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('figures/q3_harris_compare.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n结果已保存到 figures/q3_harris_steps.png 和 figures/q3_harris_compare.png")
