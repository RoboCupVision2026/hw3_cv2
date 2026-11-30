#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
作业3.2
题目要求
  手动实现 Canny 边缘检测算法
    (1) 允许调用 opencv 库函数
    (2) 可视化展示边缘检测结果

本代码；
1. 高斯模糊降噪
2. Sobel 求梯度幅值和方向
3. 非极大值抑制（沿梯度方向只保留局部最大，把粗边缘削成一条线）
4. 双阈值 + 滞后连接（弱边缘只有连到强边缘才保留）
5. 与 cv2.Canny 对比，并展示不同阈值的效果
6. 输出 3 张图

"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "output"))
IMG_DIR = os.path.abspath(os.path.join(HERE, "..", "images"))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"savefig.dpi": 150, "axes.titleweight": "bold", "font.size": 9})


# ---------------------------------------------------------------- 梯度
def sobel_grad(gray):
    """
    Sobel 求 Gx, Gy，返回幅值和方向（度）
    """
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx))
    return mag, ang


# ---------------------------------------------------------------- NMS
def non_max_suppression(mag, ang):
    """
    非极大值抑制：沿梯度方向比较左右两个邻居，只有最大的那个点保留

    梯度方向先量化成 4 个扇区每个扇区指定一组比较对象，
    这样不用做双线性插值也能得到很接近的结果。
    """
    h, w = mag.shape
    p = np.pad(mag, 1, mode="constant")          # 外面补一圈 0，方便取
    center = mag
    left, right = p[1:-1, :-2], p[1:-1, 2:]
    up, down = p[:-2, 1:-1], p[2:, 1:-1]
    nw, se = p[:-2, :-2], p[2:, 2:]
    ne, sw = p[:-2, 2:], p[2:, :-2]

    a = ang % 180.0                              #
    s0 = (a < 22.5) | (a >= 157.5)              
    s45 = (a >= 22.5) & (a < 67.5)            
    s90 = (a >= 67.5) & (a < 112.5)             
    s135 = (a >= 112.5) & (a < 157.5)           

    keep = np.zeros((h, w), dtype=bool)
    keep[s0] = (center[s0] >= left[s0]) & (center[s0] >= right[s0])
    keep[s45] = (center[s45] >= nw[s45]) & (center[s45] >= se[s45])
    keep[s90] = (center[s90] >= up[s90]) & (center[s90] >= down[s90])
    keep[s135] = (center[s135] >= ne[s135]) & (center[s135] >= sw[s135])

    return np.where(keep, center, 0.0)


# ---------------------------------------------------------------- 双阈值
def hysteresis(nms_mag, low, high):
    """
    双阈值 + 滞后连接

    > high 的像素直接定为边缘（强边缘）；
    low~high 之间的像素是弱边缘，只有和强边缘连通时才保留；
    < low 的直接丢掉。
    """
    strong = nms_mag >= high
    weak = (nms_mag >= low) & ~strong

    out = (strong.astype(np.uint8)) * 255
    kernel = np.ones((3, 3), np.uint8)
    while True:                                   
        grown = cv2.dilate(out, kernel) > 0
        new = grown & weak & (out == 0)
        if not new.any():
            break
        out[new] = 255
    return out


def canny_manual(gray, low, high, ksize=5, sigma=1.4):
    """
    完整流程：高斯平滑 -> Sobel -> NMS -> 双阈值，返回中间结果
    """
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    mag, ang = sobel_grad(blurred)
    nms = non_max_suppression(mag, ang)
    strong = (nms >= high)
    weak = (nms >= low) & ~strong
    edges = hysteresis(nms, low, high)
    return {
        "blurred": blurred, "mag": mag, "ang": ang, "nms": nms,
        "strong": strong, "weak": weak, "edges": edges,
    }


def auto_thresholds(nms_mag, low_ratio=0.4, high_pct=90):
    """
    用 NMS 幅值的分位数定阈值，换图片也能自适应
    """
    valid = nms_mag[nms_mag > 0]
    high = float(np.percentile(valid, high_pct))
    return high * low_ratio, high


# ---------------------------------------------------------------- 出图
def show(ax, img, title, **kw):
    ax.imshow(img, **kw)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {path}")
    return path


# 图 1
def fig_pipeline(gray, res, low, high):
    """六个中间步骤，一眼看清 Canny 在干什么"""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))

    show(axes[0, 0], gray, "1. original (gray)", cmap="gray")
    show(axes[0, 1], res["blurred"], "2. gaussian blur (denoise)", cmap="gray")
    show(axes[0, 2], res["mag"], f"3. gradient magnitude\nmax = {res['mag'].max():.0f}",
         cmap="gray", vmax=np.percentile(res["mag"], 99))

    show(axes[1, 0], res["nms"], "4. after NMS (thinned)\nthick edges -> 1px lines",
         cmap="gray", vmax=np.percentile(res["nms"], 99))

    # 强/弱边缘用颜色区分：红=强，黄=弱
    color = np.zeros(gray.shape + (3,), np.uint8)
    color[res["weak"]] = (255, 220, 0)
    color[res["strong"]] = (255, 40, 40)
    axes[1, 1].imshow(color)
    axes[1, 1].set_title(f"5. double threshold\nred = strong (> {high:.0f}), "
                         f"yellow = weak ({low:.0f}~{high:.0f})", fontsize=9)
    axes[1, 1].axis("off")

    show(axes[1, 2], res["edges"], f"6. final edges (hysteresis)\n"
                                   f"{int((res['edges'] > 0).sum())} pixels", cmap="gray")

    fig.suptitle("Canny pipeline — hand-written (NMS + double threshold)", fontweight="bold")
    return save(fig, "h3_02_canny_pipeline.png")


# 图 2
def cv2_canny_matched(gray, target_ratio):
    """
    二分搜索 cv2.Canny 的高阈值，让它的边缘密度和手写结果一致

    cv2.Canny 内部用 L1 梯度（|Gx|+|Gy|），手写版用 L2（sqrt(Gx²+Gy²)），
    尺度不同，同一个阈值数字没有可比性，所以对齐密度后再比重合度才公平。
    """
    lo, hi = 1.0, 1000.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if (cv2.Canny(gray, mid * 0.4, mid) > 0).mean() > target_ratio:
            lo = mid
        else:
            hi = mid
    high = (lo + hi) / 2
    return cv2.Canny(gray, high * 0.4, high), high


def fig_compare(gray, res, low, high):
    """与 cv2.Canny 对比，用膨胀后 IoU 量化重合度"""
    mine = (res["edges"] > 0)
    theirs_img, cv_high = cv2_canny_matched(res["blurred"], mine.mean())
    theirs = theirs_img > 0

    k = np.ones((3, 3), np.uint8)
    a = cv2.dilate(mine.astype(np.uint8), k) > 0
    b = cv2.dilate(theirs.astype(np.uint8), k) > 0
    iou = (a & b).sum() / max((a | b).sum(), 1)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    show(axes[0], res["edges"], f"manual Canny\n{int(mine.sum())} px "
                                f"({mine.mean()*100:.2f}%)", cmap="gray")
    show(axes[1], theirs_img,
         f"cv2.Canny(low={cv_high*0.4:.0f}, high={cv_high:.0f})\n"
         f"thresholds matched to same edge density\n"
         f"{int(theirs.sum())} px ({theirs.mean()*100:.2f}%)", cmap="gray")

    diff = np.zeros(gray.shape + (3,), np.uint8)
    diff[b & ~a] = (0, 160, 255)
    diff[a & ~b] = (255, 60, 0)
    diff[a & b] = (120, 120, 120)
    axes[2].imshow(diff)
    axes[2].set_title(f"overlap after 1px dilation\nIoU = {iou*100:.1f}%\n"
                      f"orange = only cv2, blue = only mine", fontsize=9)
    axes[2].axis("off")

    fig.suptitle("Hand-written Canny vs cv2.Canny (edge density matched)", fontweight="bold")
    save(fig, "h3_02_canny_compare.png")
    return iou, cv_high


# 图 3
def fig_thresholds(gray, mag, ang):
    """阈值组合对结果的影响"""
    nms = non_max_suppression(mag, ang)
    cases = [(0.2, 85), (0.4, 90), (0.6, 95)]
    fig, axes = plt.subplots(1, len(cases) + 1, figsize=(4.0 * (len(cases) + 1), 3.8))
    show(axes[0], gray, "original", cmap="gray")

    info = []
    for ax, (ratio, pct) in zip(axes[1:], cases):
        low, high = auto_thresholds(nms, ratio, pct)
        edges = hysteresis(nms, low, high)
        pct_px = (edges > 0).mean() * 100
        show(ax, edges, f"low={low:.0f}, high={high:.0f}\n{pct_px:.2f}% pixels are edge",
             cmap="gray")
        info.append((low, high, pct_px))

    fig.suptitle("Effect of thresholds — higher high-threshold = fewer, cleaner edges",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "h3_02_canny_thresholds.png")
    return info


def find_image():
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        p = os.path.join(IMG_DIR, "sample" + ext)
        if os.path.exists(p):
            return p
    return None


#  main
def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else find_image()
    if not path or not os.path.exists(path):
        print("用法: python canny.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    print("作业3 第2题：手动实现 Canny")
    print(f"图片: {path}  -> 灰度 {gray.shape[1]}x{gray.shape[0]}")

    # 先算一次梯度，用分位数定阈值
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    mag, ang = sobel_grad(blurred)
    nms_all = non_max_suppression(mag, ang)
    low, high = auto_thresholds(nms_all)

    res = canny_manual(gray, low, high)
    print(f"阈值: low={low:.1f}, high={high:.1f}")
    print(f"NMS 后非零像素: {int((res['nms'] > 0).sum())}")
    print(f"强边缘: {int(res['strong'].sum())}，弱边缘: {int(res['weak'].sum())}")
    print(f"最终边缘: {int((res['edges'] > 0).sum())} "
          f"({(res['edges'] > 0).mean()*100:.2f}% 像素)")

    iou, cv_high = fig_compare(gray, res, low, high)
    print(f"与 cv2.Canny 重合度(IoU, 膨胀1px, 密度对齐后 cv high={cv_high:.0f}): {iou*100:.1f}%")

    fig_pipeline(gray, res, low, high)
    info = fig_thresholds(gray, mag, ang)

    print()
    print(f"{'low':>8}{'high':>8}{'边缘像素占比':>14}")
    print("-" * 30)
    for lo, hi, pct in info:
        print(f"{lo:>8.0f}{hi:>8.0f}{pct:>13.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
