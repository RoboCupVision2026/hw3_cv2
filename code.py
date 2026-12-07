import cv2
import numpy as np
import matplotlib.pyplot as plt

# matplotlib 显示中文：优先使用系统中已有的中文字体（Linux / Windows 都能兼容）
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",    # Linux 常见
    "SimHei",              # Windows 常见
    "Microsoft YaHei",     # Windows 常见
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False   # 让坐标轴上的负号正常显示
IMAGE_PATH = "lena.jpg"

def sobel_gradient(gray):

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.degrees(np.arctan2(gy, gx))
    return gx, gy, magnitude, angle

def non_maximum_suppression(magnitude, angle):

    h, w = magnitude.shape
    nms = np.zeros_like(magnitude)

    # 最外圈像素没有完整的 8 邻域，直接跳过（保持 0）
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            a = angle[i, j]   # 当前像素的梯度方向

            # 把方向分成 4 类，每类比较"沿梯度方向"的两个邻居。
            # 注意图像坐标是 (行 i, 列 j)，i 向下增大、j 向右增大。
            if a < 22.5 or a >= 157.5:
                # 0° 附近：梯度大致水平 -> 比较左右两个像素
                n1 = magnitude[i, j + 1]
                n2 = magnitude[i, j - 1]
            elif a < 67.5:
                # 45° 附近：梯度朝右下 / 左上 -> 比较主对角线
                n1 = magnitude[i + 1, j + 1]
                n2 = magnitude[i - 1, j - 1]
            elif a < 112.5:
                # 90° 附近：梯度大致垂直 -> 比较上下两个像素
                n1 = magnitude[i + 1, j]
                n2 = magnitude[i - 1, j]
            else:
                # 135° 附近：梯度朝左下 / 右上 -> 比较副对角线
                n1 = magnitude[i + 1, j - 1]
                n2 = magnitude[i - 1, j + 1]

            # 当前像素的幅值不小于两个邻居（即局部最大）才保留
            if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
                nms[i, j] = magnitude[i, j]

    return nms


def double_threshold(magnitude, low_threshold, high_threshold):

    strong = magnitude >= high_threshold
    weak = (magnitude >= low_threshold) & (magnitude < high_threshold)
    return strong, weak


def hysteresis(strong, weak):

    h, w = strong.shape
    edges = np.zeros((h, w), dtype=np.uint8)
    edges[strong] = 255

    # 用列表当"栈"：先把所有强边缘像素放进去，然后不断弹出、向外扩散。
    stack = []
    ys, xs = np.where(strong)
    for k in range(len(ys)):
        stack.append((ys[k], xs[k]))

    while len(stack) > 0:
        y, x = stack.pop()
        # 检查当前像素的 8 邻域
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue   # 跳过自己
                ny = y + dy
                nx = x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:# 越界就跳过
                    continue
                if weak[ny, nx] and edges[ny, nx] == 0:#如果邻居是弱边缘、而且还没有被标记成边缘，就升级它并继续扩散
                    edges[ny, nx] = 255
                    stack.append((ny, nx))

    return edges


def manual_canny(gray, sigma=1.4, low_threshold=50, high_threshold=150):

    # 第 1 步：高斯滤波降噪（调库）
    # 求导会放大噪声，所以先做平滑。sigma=1.4、5x5 的核是常用取值。
    blurred = cv2.GaussianBlur(gray, (5, 5), sigma)

    # 第 2 步：用 Sobel 求水平和垂直方向的梯度（调库）
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

    # 梯度幅值和方向（基础运算）
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.degrees(np.arctan2(gy, gx))
    # 把角度从 -180 ~ 180 映射到 0 ~ 180（相差 180° 的方向是同一条直线，可以合并）
    angle[angle < 0] += 180
    nms = non_maximum_suppression(magnitude, angle)
    strong, weak = double_threshold(nms, low_threshold, high_threshold)
    edges = hysteresis(strong, weak)

    return {
        "blurred": blurred,
        "gx": gx,
        "gy": gy,
        "magnitude": magnitude,
        "angle": angle,
        "nms": nms,
        "strong": strong,
        "weak": weak,
        "edges": edges,
    }

def manual_harris(gray, k=0.04, threshold_ratio=0.01, nms_size=3):

    img = gray.astype(np.float32)

    # 第 1 步：求水平 / 垂直梯度（调库）
    Ix = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

    # 第 2 步：结构张量需要的三个乘积
    Ixx = Ix * Ix
    Ixy = Ix * Iy
    Iyy = Iy * Iy

    # 第 3 步：高斯加权（在窗口内做加权求和，得到结构张量的三个元素）
    # 这里用 cv2.GaussianBlur 代替手写窗口循环，它就是一个加权求和
    Sxx = cv2.GaussianBlur(Ixx, (5, 5), 1.5)
    Sxy = cv2.GaussianBlur(Ixy, (5, 5), 1.5)
    Syy = cv2.GaussianBlur(Iyy, (5, 5), 1.5)

    # 第 4 步：Harris 响应 R = det(M) - k * trace(M)^2（手写）
    det_M = Sxx * Syy - Sxy * Sxy     # 行列式
    trace_M = Sxx + Syy               # 迹
    R = det_M - k * trace_M * trace_M

    # 第 5 步：阈值 + 非极大值抑制（手写，朴素双重循环）
    threshold = threshold_ratio * R.max()

    h, w = R.shape
    half = nms_size // 2
    corners = []

    for i in range(half, h - half):
        for j in range(half, w - half):
            # 先看是否超过阈值
            if R[i, j] > threshold:
                # 取出 nms_size x nms_size 的邻域，如果自己是邻域里的最大值，就当作角点
                window = R[i - half:i + half + 1, j - half:j + half + 1]
                if R[i, j] == window.max():
                    # 保存成 (x, y) = (列, 行)，方便画图时直接当坐标用
                    corners.append((j, i))

    return {
        "Ix": Ix,
        "Iy": Iy,
        "Sxx": Sxx,
        "Sxy": Sxy,
        "Syy": Syy,
        "det": det_M,
        "trace": trace_M,
        "R": R,
        "threshold": threshold,
        "corners": corners,
    }


def manual_hist_equalize(gray):
    total = gray.shape[0] * gray.shape[1]   # 像素总数

    # 第 1 步：统计直方图（每个灰度值有多少个像素）
    # np.bincount 就是"数每个数出现了几次"，属于基础的统计函数，可以直接调库
    hist = np.bincount(gray.ravel(), minlength=256)

    # 第 2 步：归一化并累加，得到累积分布函数 CDF（手写，朴素循环）
    cdf = np.zeros(256, dtype=np.float64)
    acc = 0
    for i in range(256):
        acc = acc + hist[i]
        cdf[i] = acc / total

    # 第 3 步：按 CDF 建立映射表（手写，朴素循环）
    # 公式：新灰度 = round(255 * CDF(旧灰度))
    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        mapping[i] = int(round(255 * cdf[i]))

    # 第 4 步：用映射表把原图每个像素替换成新值（查表）
    equalized = mapping[gray]

    return equalized, hist, mapping


def main():
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None:
        print("读取图片失败：请确认 lena.jpg 和 code.py 在同一个文件夹，")
        print("并在该文件夹下运行：python code.py")
        return

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)   # 灰度图，4 道题都用它
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)     # 彩色图，只用来显示

    print("图片尺寸:", img_bgr.shape)
    print("灰度范围:", img_gray.min(), "~", img_gray.max())

    # 第 1 题：Sobel 梯度算子
    print("\n===== 第 1 题：Sobel 梯度算子 =====")
    gx, gy, magnitude, angle = sobel_gradient(img_gray)
    print("Gx 范围: %.1f ~ %.1f" % (gx.min(), gx.max()))
    print("Gy 范围: %.1f ~ %.1f" % (gy.min(), gy.max()))
    print("梯度幅值范围: %.1f ~ %.1f" % (magnitude.min(), magnitude.max()))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("第 1 题：Sobel 梯度算子")

    axes[0, 0].imshow(np.abs(gx), cmap="gray")
    axes[0, 0].set_title("|Gx|（水平方向梯度）")

    axes[0, 1].imshow(np.abs(gy), cmap="gray")
    axes[0, 1].set_title("|Gy|（垂直方向梯度）")

    axes[1, 0].imshow(magnitude, cmap="gray")
    axes[1, 0].set_title("梯度幅值 |∇f| = sqrt(Gx² + Gy²)")

    # 方向用 hsv 彩色显示，不同颜色代表不同角度
    im = axes[1, 1].imshow(angle, cmap="hsv", vmin=-180, vmax=180)
    axes[1, 1].set_title("梯度方向（角度）")
    plt.colorbar(im, ax=axes[1, 1])

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # 第 2 题：手动实现 Canny 边缘检测
    print("\n===== 第 2 题：手动实现 Canny 边缘检测 =====")
    canny = manual_canny(img_gray, sigma=1.4,
                         low_threshold=50, high_threshold=150)
    print("强边缘像素数:", int(canny["strong"].sum()))
    print("弱边缘像素数:", int(canny["weak"].sum()))
    print("最终边缘像素数:", int((canny["edges"] == 255).sum()))

    # 和 cv2.Canny 做对照
    opencv_edges = cv2.Canny(img_gray, 50, 150)
    print("cv2.Canny 对照：边缘像素数 =", int((opencv_edges > 0).sum()))
    print("说明：手工版先做了高斯平滑、用的是 L2 幅值，OpenCV 内部实现不同，")
    print("      所以边缘数量有差别是正常现象，看视觉效果是否一致即可。")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("第 2 题：手动实现 Canny 边缘检测")

    axes[0, 0].imshow(canny["blurred"], cmap="gray")
    axes[0, 0].set_title("① 高斯平滑")

    axes[0, 1].imshow(canny["magnitude"], cmap="gray")
    axes[0, 1].set_title("② 梯度幅值")

    axes[0, 2].imshow(canny["nms"], cmap="gray")
    axes[0, 2].set_title("③ 非极大值抑制（NMS）")

    # 双阈值结果用彩色显示：白色 = 强边缘，灰色 = 弱边缘
    h, w = img_gray.shape
    threshold_vis = np.zeros((h, w, 3), dtype=np.uint8)
    threshold_vis[canny["strong"]] = [255, 255, 255]
    threshold_vis[canny["weak"]] = [128, 128, 128]
    axes[1, 0].imshow(threshold_vis)
    axes[1, 0].set_title("④ 双阈值（白=强边缘，灰=弱边缘）")

    axes[1, 1].imshow(canny["edges"], cmap="gray")
    axes[1, 1].set_title("⑤ 滞后连接后的最终边缘")

    axes[1, 2].imshow(opencv_edges, cmap="gray")
    axes[1, 2].set_title("⑥ cv2.Canny 对照")

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # 第 3 题：手动实现 Harris 角点检测
    print("\n===== 第 3 题：手动实现 Harris 角点检测 =====")
    harris = manual_harris(img_gray, k=0.04, threshold_ratio=0.01, nms_size=3)
    corners = harris["corners"]
    print("Harris 响应 R 的范围: %.3e ~ %.3e" % (harris["R"].min(), harris["R"].max()))
    print("使用的阈值（R.max() 的 1%%）: %.3e" % harris["threshold"])
    print("手工检测到的角点数:", len(corners))

    # 和 cv2.cornerHarris 做对照
    R_opencv = cv2.cornerHarris(img_gray.astype(np.float32),
                                blockSize=2, ksize=3, k=0.04)
    opencv_corner_mask = R_opencv > 0.01 * R_opencv.max()
    print("cv2.cornerHarris 对照：角点像素数 =", int(opencv_corner_mask.sum()))
    print("cv2.cornerHarris 响应范围: %.3e ~ %.3e" % (R_opencv.min(), R_opencv.max()))
    print("注意：手工版 R 和 OpenCV 版 R 的量级可能不一样（和输入尺度、内部归一化有关），")
    print("      所以两边都是按各自 R.max() 的比例取阈值，不能直接拿绝对阈值互套。")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("第 3 题：手动实现 Harris 角点检测")

    axes[0, 0].imshow(img_gray, cmap="gray")
    axes[0, 0].set_title("原图（灰度）")

    R_show = np.clip(harris["R"], 0, 0.05 * harris["R"].max())
    im = axes[0, 1].imshow(R_show, cmap="hot")
    axes[0, 1].set_title("Harris 响应 R（正值，截断到 5% 最大值显示）")
    plt.colorbar(im, ax=axes[0, 1])

    # 在灰度图上用红色 "+" 标出检测到的角点
    axes[1, 0].imshow(img_gray, cmap="gray")
    if len(corners) > 0:
        xs = [p[0] for p in corners]   # p[0] 是 x（列）
        ys = [p[1] for p in corners]   # p[1] 是 y（行）
        axes[1, 0].plot(xs, ys, "r+", markersize=5)
    axes[1, 0].set_title("手工检测的角点（共 %d 个）" % len(corners))

    axes[1, 1].imshow(opencv_corner_mask, cmap="gray")
    axes[1, 1].set_title("cv2.cornerHarris 对照（白色为角点）")

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # 第 4 题：手动实现直方图均衡化
    print("\n===== 第 4 题：手动实现直方图均衡化 =====")
    eq_gray, hist, mapping = manual_hist_equalize(img_gray)
    eq_hist = np.bincount(eq_gray.ravel(), minlength=256)   # 均衡后的直方图
    print("均衡前：均值 %.2f，标准差 %.2f" % (img_gray.mean(), img_gray.std()))
    print("均衡后：均值 %.2f，标准差 %.2f" % (eq_gray.mean(), eq_gray.std()))
    print("映射表示例：旧灰度 20 -> %d，100 -> %d，200 -> %d"
          % (mapping[20], mapping[100], mapping[200]))

    # 和 cv2.equalizeHist 做对照
    eq_opencv = cv2.equalizeHist(img_gray)
    diff_count = int(np.sum(eq_gray != eq_opencv))
    print("与 cv2.equalizeHist 对照：不同像素数 =", diff_count)

    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    y_eq, _, _ = manual_hist_equalize(y_channel)
    color_eq_bgr = cv2.cvtColor(
        cv2.merge([y_eq, cr_channel, cb_channel]), cv2.COLOR_YCrCb2BGR)
    color_eq_rgb = cv2.cvtColor(color_eq_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("第 4 题：手动实现直方图均衡化")

    axes[0, 0].imshow(img_gray, cmap="gray")
    axes[0, 0].set_title("原灰度图")

    axes[0, 1].imshow(eq_gray, cmap="gray")
    axes[0, 1].set_title("均衡化后的灰度图")

    # 直方图直接用 matplotlib 的 bar 画（横轴 0~255，纵轴像素个数）
    axes[0, 2].bar(np.arange(256), hist, width=1.0, color="gray")
    axes[0, 2].set_title("原灰度图直方图")
    axes[0, 2].set_xlim(0, 255)

    axes[1, 0].bar(np.arange(256), eq_hist, width=1.0, color="gray")
    axes[1, 0].set_title("均衡化后直方图")
    axes[1, 0].set_xlim(0, 255)

    axes[1, 1].imshow(img_rgb)
    axes[1, 1].set_title("原彩色图")

    axes[1, 2].imshow(color_eq_rgb)
    axes[1, 2].set_title("彩色图均衡（只处理亮度通道 Y）")

    for ax in [axes[0, 0], axes[0, 1], axes[1, 1], axes[1, 2]]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    print("\n全部 4 道题运行完成。")


if __name__ == "__main__":
    main()
