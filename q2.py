# 作业3 第2题：手动实现 Canny 边缘检测
# 一共五步：高斯模糊 -> 求梯度 -> 非极大值抑制(NMS) -> 双阈值 -> 边缘连接

import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import gaussian_filter, label

# 画图要显示中文（Windows 一般是 SimHei，Linux 用后面的字体兜底）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读图
img = cv2.imread('test.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def nms(m, theta):
    """第3步：非极大值抑制，把好几像素宽的边缘压成一条线"""

    h, w = m.shape # 高度和宽度
    out = np.zeros_like(m) # 输出图像，初始为全0

    # 角度转成 0~180 度，方便分成 4 个方向
    angle = theta * 180.0 / np.pi
    angle[angle < 0] += 180

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            # 存储梯度方向上相邻像素的值，初始化为最大值 255
            q = 255 
            r = 255

            # 按梯度方向找两侧的邻居，比较完不是局部最大就扔掉
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = m[i, j + 1]
                r = m[i, j - 1]
            elif 22.5 <= angle[i, j] < 67.5:
                q = m[i + 1, j - 1]
                r = m[i - 1, j + 1]
            elif 67.5 <= angle[i, j] < 112.5:
                q = m[i + 1, j]
                r = m[i - 1, j]
            elif 112.5 <= angle[i, j] < 157.5:
                q = m[i - 1, j - 1]
                r = m[i + 1, j + 1]

            if (m[i, j] >= q) and (m[i, j] >= r):
                out[i, j] = m[i, j]
            else:
                out[i, j] = 0

    return out


def shuang_yuzhi(m, low, high):
    """第4步：双阈值，大于 high 的算强边缘(255)，在中间的是弱边缘(75)"""
    # 先初始化强边缘和弱边缘的图像 初始化是全0，强边缘像素设为255，弱边缘像素设为75
    strong = np.zeros_like(m)
    weak = np.zeros_like(m)
    strong[m >= high] = 255
    weak[(m >= low) & (m < high)] = 75
    return strong, weak


def lian_jie(strong, weak):
    """第5步：边缘连接，弱边缘只要和强边缘 8 连通就保留（课件第 23 页的做法）"""

    # 先把强边缘和弱边缘合成一张图，再找 8 连通区域
    mask = (strong == 255) | (weak == 75)
    lab, n = label(mask, structure=np.ones((3, 3)))

    # 区域里只要有强边缘，这个区域里的弱边缘就都留下来
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(lab[strong == 255])] = True
    keep[0] = False        # 0 是背景

    return np.where(keep[lab], 255, 0).astype(np.float32)


def canny(gray_in, sigma=1.0, low=50, high=150):
    """把五个步骤串起来，每一步的结果都存下来，方便画图"""
    # 1. 先高斯模糊，不去噪的话求导会到处是假边缘
    blur = gaussian_filter(gray_in.astype(np.float32), sigma=sigma)

    # 2. Sobel 求梯度
    # 这里的卷积核和 q1.py 里的一样，都是 Sobel 算子
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    #这里的 gx 和 gy 是图像在 x 方向和 y 方向上的梯度，m 是梯度幅值，theta 是梯度方向
    gx = ndimage.convolve(blur, kx)
    gy = ndimage.convolve(blur, ky)
    m = np.sqrt(gx ** 2 + gy ** 2)
    theta = np.arctan2(gy, gx)

    # 3~5
    n = nms(m, theta)
    strong, weak = shuang_yuzhi(n, low, high)
    final = lian_jie(strong, weak)

    return {'blur': blur, 'gx': gx, 'gy': gy, 'm': m, 'theta': theta,
            'nms': n, 'strong': strong, 'weak': weak, 'final': final}


t0 = time.time()
res = canny(gray)
t1 = time.time()

print("手写 Canny 用时: %.1f ms" % ((t1 - t0) * 1000))
print("强边缘像素:", np.sum(res['strong'] == 255))
print("弱边缘像素:", np.sum(res['weak'] == 75))
print("最终边缘像素:", np.sum(res['final'] == 255))
print("边缘密度: %.2f%%" % (np.sum(res['final'] == 255) / gray.size * 100))

# 把每一步的结果都画出来，3x3 九宫格
fig, axes = plt.subplots(3, 3, figsize=(18, 15))

axes[0, 0].imshow(gray, cmap='gray')
axes[0, 0].set_title('原图（灰度）', fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow(res['blur'], cmap='gray')
axes[0, 1].set_title('① 高斯模糊', fontsize=14)
axes[0, 1].axis('off')

axes[0, 2].imshow(res['m'], cmap='gray')
axes[0, 2].set_title('② 梯度幅值', fontsize=14)
axes[0, 2].axis('off')

axes[1, 0].imshow(res['gx'], cmap='gray')
axes[1, 0].set_title('Gx', fontsize=14)
axes[1, 0].axis('off')

axes[1, 1].imshow(res['gy'], cmap='gray')
axes[1, 1].set_title('Gy', fontsize=14)
axes[1, 1].axis('off')

axes[1, 2].imshow(res['theta'] * 180 / np.pi, cmap='hsv')
axes[1, 2].set_title('梯度方向', fontsize=14)
axes[1, 2].axis('off')

axes[2, 0].imshow(res['nms'], cmap='gray')
axes[2, 0].set_title('③ 非极大值抑制', fontsize=14)
axes[2, 0].axis('off')

axes[2, 1].imshow(res['strong'] + res['weak'], cmap='gray')
axes[2, 1].set_title('④ 双阈值（白=强，灰=弱）', fontsize=14)
axes[2, 1].axis('off')

axes[2, 2].imshow(res['final'], cmap='gray')
axes[2, 2].set_title('⑤ 最终边缘', fontsize=14)
axes[2, 2].axis('off')

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/q2_canny_steps.png', dpi=150, bbox_inches='tight')
plt.show()

# 和 OpenCV 的 Canny 对比一下
cv_edge = cv2.Canny(gray, 50, 150)
diff = np.abs(res['final'].astype(int) - cv_edge.astype(int))

print("\n=== 和 OpenCV 对比 ===")
print("OpenCV 边缘像素:", np.sum(cv_edge == 255))
print("不同像素:", np.sum(diff > 0))
print("相似度: %.2f%%" % ((1 - np.sum(diff > 0) / gray.size) * 100))

# 看看阈值和模糊程度对结果的影响
edge_low = cv2.Canny(gray, 30, 100)
edge_high = cv2.Canny(gray, 100, 200)
edge_blur = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.5), 50, 150)

print("\n=== 参数影响 ===")
print("低阈值 (30, 100):", np.sum(edge_low == 255), "像素")
print("标准阈值 (50, 150):", np.sum(cv_edge == 255), "像素")
print("高阈值 (100, 200):", np.sum(edge_high == 255), "像素")
print("先做强模糊再检测:", np.sum(edge_blur == 255), "像素")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

axes[0, 0].imshow(res['final'], cmap='gray')
axes[0, 0].set_title('手写实现', fontsize=14)
axes[0, 0].axis('off')

axes[0, 1].imshow(cv_edge, cmap='gray')
axes[0, 1].set_title('OpenCV 实现', fontsize=14)
axes[0, 1].axis('off')

axes[0, 2].imshow(diff, cmap='hot')
axes[0, 2].set_title('差异图', fontsize=14)
axes[0, 2].axis('off')

axes[1, 0].imshow(edge_low, cmap='gray')
axes[1, 0].set_title('低阈值 (30, 100)', fontsize=14)
axes[1, 0].axis('off')

axes[1, 1].imshow(edge_high, cmap='gray')
axes[1, 1].set_title('高阈值 (100, 200)', fontsize=14)
axes[1, 1].axis('off')

axes[1, 2].imshow(edge_blur, cmap='gray')
axes[1, 2].set_title('先做强模糊', fontsize=14)
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('figures/q2_canny_compare.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n结果已保存到 figures/q2_canny_steps.png 和 figures/q2_canny_compare.png")
