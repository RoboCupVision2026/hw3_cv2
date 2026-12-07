# 作业3 第1题：自己实现一种梯度算子（Sobel），对图像滤波并可视化结果
# 思路：转灰度 -> 用两个 3x3 核分别卷积 -> 算出幅值和方向 -> 画出来

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage #这个模块提供了多维图像处理的函数，包括卷积、滤波、插值等操作。它是 SciPy 库的一部分，专门用于处理图像和信号数据。

# 画图要显示中文（Windows 一般是 SimHei，Linux 用后面的字体兜底）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 读图
img = cv2.imread('test.jpg')

#OpenCV 读出来是 BGR 顺序，matplotlib 是 RGB 顺序
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

# 梯度要算小数，先转成 float，不然后面 uint8 会溢出
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
print("图像大小:", gray.shape, " 灰度范围:", gray.min(), "~", gray.max())

# Sobel 的两个核，kx 看横向变化，ky 看纵向变化
# Sobel算子是一个离散微分算子，用于计算图像的梯度。它通过卷积操作来检测图像中的边缘。Sobel算子有两个方向的核，一个用于检测水平边缘（kx），另一个用于检测垂直边缘（ky）
kx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]], dtype=np.float64) # 这是一个3x3的卷积核，用于计算图像在水平方向上的梯度。它通过对图像进行卷积操作，突出显示图像中水平边缘的变化。
ky = np.array([[-1, -2, -1],
               [0, 0, 0],
               [1, 2, 1]], dtype=np.float64) # 这是一个3x3的卷积核，用于计算图像在纵向方向上的梯度。它通过对图像进行卷积操作，突出显示图像中纵向边缘的变化。

# 用卷积求两个方向的梯度
gx = ndimage.convolve(gray, kx)
gy = ndimage.convolve(gray, ky)

# 幅值表示变化有多强，方向表示变化朝哪边 幅值是一个标量，表示梯度的大小
# 计算幅值 幅值是为了比较自己实现的 Sobel 算子和 OpenCV 提供的 Sobel 算子的结果是否一致。通过计算幅值，可以看到两者在边缘检测上的差异
m = np.sqrt(gx ** 2 + gy ** 2)

# 方向用 arctan2 算，返回 -pi~pi 弧度
theta = np.arctan2(gy, gx) * 180 / np.pi

print("梯度幅值范围: %.1f ~ %.1f" % (m.min(), m.max()))
print("梯度方向范围: %.1f ~ %.1f 度" % (theta.min(), theta.max()))

# （卷积和相关的符号相反，所以比幅值；边界填充方式两边不一样，最外圈不算）
# cv2.Sobel() 是 OpenCV 提供的一个函数，用于计算图像的梯度。它使用 Sobel 算子来检测图像中的边缘。参数说明：
# gray: 输入的灰度图像。
# cv2.CV_64F: 输出图像的深度，这里指定为 64 位浮点数，以便保留梯度的精度。
# 1: 表示在 x 方向上计算梯度，0 表示在 y 方向上不计算梯度。
# ksize=3: Sobel 算子的大小，这里使用 3x3 的卷积核。
gx_cv = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
gy_cv = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
m_cv = np.sqrt(gx_cv ** 2 + gy_cv ** 2)
print("和 cv2.Sobel 的幅值最大差异: %.2e" % np.abs(m - m_cv)[1:-1, 1:-1].max())

# 梯度有正有负，直接 imshow 负值会被当 0 显示成黑的，先取绝对值/归一化
gx8 = cv2.convertScaleAbs(gx)
gy8 = cv2.convertScaleAbs(gy)

# 归一化
m8 = np.uint8(np.clip(m / m.max() * 255, 0, 255))
fig, axes = plt.subplots(1, 5, figsize=(22, 5))

axes[0].imshow(img_rgb)
axes[0].set_title('原图', fontsize=14)
axes[0].axis('off')

axes[1].imshow(gx8, cmap='gray')
axes[1].set_title('Gx（横向梯度）', fontsize=14)
axes[1].axis('off')

axes[2].imshow(gy8, cmap='gray')
axes[2].set_title('Gy（纵向梯度）', fontsize=14)
axes[2].axis('off')

axes[3].imshow(m8, cmap='gray')
axes[3].set_title('梯度幅值', fontsize=14)
axes[3].axis('off')

axes[4].imshow(theta, cmap='hsv')
axes[4].set_title('梯度方向', fontsize=14)
axes[4].axis('off')

plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/q1_sobel.png', dpi=150, bbox_inches='tight')
plt.show()

print("结果已保存到 figures/q1_sobel.png")
