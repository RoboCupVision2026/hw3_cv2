# 姓名：朱大为
import numpy as np
import cv2
import matplotlib.pyplot as plt

img = cv2.imread('original.png', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("无法读取 original.png")

blur = cv2.GaussianBlur(img, (5, 5), sigmaX=1.4)

# 梯度幅值与方向
gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0)
gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1)
magnitude = np.hypot(gx, gy)
angle = np.degrees(np.arctan2(gy, gx)) % 180

# 沿梯度方向进行非极大值抑制
H, W = magnitude.shape
nms = np.zeros_like(magnitude)
for y in range(1, H - 1):
    for x in range(1, W - 1):
        a = angle[y, x]
        m = magnitude[y, x]

        # 根据梯度方向，选出这条方向上的前后两个邻居
        if a < 22.5 or a >= 157.5:       # 接近 0°：左、右
            n1 = magnitude[y, x - 1]
            n2 = magnitude[y, x + 1]
        elif a < 67.5:                   # 图像的 y 轴向下，45° 对应左上和右下
            n1 = magnitude[y - 1, x - 1]
            n2 = magnitude[y + 1, x + 1]
        elif a < 112.5:                  # 90°：上、下
            n1 = magnitude[y - 1, x]
            n2 = magnitude[y + 1, x]
        else:                            # 135°：右上、左下
            n1 = magnitude[y - 1, x + 1]
            n2 = magnitude[y + 1, x - 1]

        # 两个相邻像素幅值相等时，只保留一侧。
        if m > n1 and m >= n2:
            nms[y, x] = m

# 比较抑制前后的梯度幅值
limit = max(1, np.percentile(magnitude, 99))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(magnitude, cmap='gray', vmin=0, vmax=limit)
axes[0].set_title('gradient magnitude')
axes[0].axis('off')

axes[1].imshow(nms, cmap='gray', vmin=0, vmax=limit)
axes[1].set_title('after NMS')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('canny_nms_compare.png', dpi=150, bbox_inches='tight')

# 阈值筛选与弱边缘连接

max_value = nms.max()
high_threshold = 0.15 * max_value
low_threshold = 0.05 * max_value

# 强边缘：大于等于高阈值
strong = (nms > 0) & (nms >= high_threshold)

# 弱边缘：大于等于低阈值，同时不是强边缘
weak = (nms > 0) & (nms >= low_threshold) & (~strong)

edges = np.zeros((H, W), dtype=np.uint8)

# 强边缘直接保留为白色
edges[strong] = 255

# 把所有强边缘像素的坐标放进栈，作为连接的起点
stack = np.argwhere(strong).tolist()

while stack:
    y, x = stack.pop()

    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:

            if dy == 0 and dx == 0:
                continue

            ny = y + dy
            nx = x + dx

            # 防止越过图像边界
            if 0 <= ny < H and 0 <= nx < W:

                if weak[ny, nx]:
                    edges[ny, nx] = 255

                    # 标记为已处理，避免重复入栈
                    weak[ny, nx] = False

                    # 新的弱边缘也变成起点，继续向外连接
                    stack.append((ny, nx))

# 两种方法使用相同的平滑图、阈值和 L2 梯度。
cv_edges = cv2.Canny(blur, low_threshold, high_threshold, L2gradient=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original')
axes[1].imshow(cv_edges, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('OpenCV Canny')
axes[2].imshow(edges, cmap='gray', vmin=0, vmax=255)
axes[2].set_title('Manual Canny')
for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.savefig('canny_compare.png', dpi=150, bbox_inches='tight')
cv2.imwrite('canny_edges.png', edges)
plt.show()
