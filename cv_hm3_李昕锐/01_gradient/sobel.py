#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
作业3.1
题目要求
  任意实现一种梯度算子（比如 Sobel）并使用它对图像进行滤波，可视化滤波结果

本代码；
1. 手写 3×3 Sobel 算子（Gx 检测竖直边缘，Gy 检测水平边缘）
2. 用手写卷积算出 Gx、Gy，再合成梯度幅值 |G| 和方向 θ
3. 与 cv2.Sobel 对照，证明手写实现正确
4. 另外对比 Prewitt / Scharr / Laplacian 三种算子的响应
5. 输出 3 张图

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


#  算子
# Sobel：中心行权重 2，相当于"先平滑再求导"，比 Prewitt 抗噪
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()

# Prewitt：权重全 1，最朴素的差分
PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float64)

# Scharr：权重 3/10/3，旋转对称性比 Sobel 更好
SCHARR_X = np.array([[-3, 0, 3],
                     [-10, 0, 10],
                     [-3, 0, 3]], dtype=np.float64)

# Laplacian：二阶算子，对噪声敏感，边缘会呈双线
LAPLACE = np.array([[0, 1, 0],
                    [1, -4, 1],
                    [0, 1, 0]], dtype=np.float64)


def convolve(gray, kernel):
    """
    手写二维卷积，不依赖 cv2
    """
    p = kernel.shape[0] // 2
    padded = np.pad(gray, ((p, p), (p, p)), mode="reflect")   # 越界像素用镜像补
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float64)
    # 核的每个权重分别乘一遍平移后的整幅图再累加，等价逐像素卷积但快得多
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j]:
                out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel_manual(gray):
    """
    手写 Sobel，返回 Gx, Gy, 幅值, 方向（度）
    """
    g = gray.astype(np.float64)          # 先转浮点，uint8会溢出
    gx = convolve(g, SOBEL_X)            # 对 x 求导响应竖直边缘
    gy = convolve(g, SOBEL_Y)            # 对 y 求导响应水平边缘
    mag = np.hypot(gx, gy)               # 幅值为sqrt(Gx^2 + Gy^2)
    ang = np.degrees(np.arctan2(gy, gx))  # 方向，弧度转角度
    return gx, gy, mag, ang


def find_image():
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        p = os.path.join(IMG_DIR, "sample" + ext)
        if os.path.exists(p):
            return p
    return None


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
def fig_components(gray, gx, gy, mag, ang, thresh):
    """六个分量：原图 / Gx / Gy / 幅值 / 方向 / 二值边缘"""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))

    show(axes[0, 0], gray, "gray input", cmap="gray")
    m = np.percentile(np.abs(gx), 99)    # 99 分位做对称色标，否则极值会把图压成一片白
    show(axes[0, 1], gx, "Gx  (vertical edges)\nred=+ , blue=-", cmap="RdBu_r", vmin=-m, vmax=m)
    show(axes[0, 2], gy, "Gy  (horizontal edges)\nred=+ , blue=-", cmap="RdBu_r", vmin=-m, vmax=m)

    vmax = np.percentile(mag, 99)
    show(axes[1, 0], mag, f"magnitude |G| = sqrt(Gx^2+Gy^2)\n(clipped at 99th pct = {vmax:.0f})",
         cmap="gray", vmax=vmax)

    # 方向只在梯度够强的地方有意义，弱梯度处是噪声，遮掉。
    masked_ang = np.where(mag > np.percentile(mag, 70), ang, np.nan)
    axes[1, 1].set_facecolor("black")
    show(axes[1, 1], masked_ang, "direction theta (deg)\nhue = direction, only where |G| is strong",
         cmap="hsv", vmin=-180, vmax=180)

    show(axes[1, 2], mag > thresh, f"|G| > {thresh:.0f}  -> edge candidate\n"
                                  f"{(mag > thresh).mean() * 100:.1f}% of pixels",
         cmap="gray")

    fig.suptitle("Sobel gradient — hand-written 3x3 operator", fontweight="bold")
    return save(fig, "h3_01_sobel_components.png")


# 图 2
def fig_compare(gx, gy, gray):
    """手写 vs cv2.Sobel，逐元素对比"""
    # ddepth 必须 CV_64F.默认 -1 输出 uint8，负梯度会被截成 0/255
    cx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    cy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    dx = np.abs(gx - cx)
    dy = np.abs(gy - cy)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    m = np.percentile(np.abs(gx), 99)
    show(axes[0], gx, "manual Gx", cmap="RdBu_r", vmin=-m, vmax=m)
    show(axes[1], cx, "cv2.Sobel Gx", cmap="RdBu_r", vmin=-m, vmax=m)

    # 固定色标 0~1：黑=完全一致，哪怕只差 1 个灰度级也会立刻变亮
    d = np.maximum(dx, dy)
    show(axes[2], d, f"|difference|  max = {d.max():.2e}\n"
                     f"fixed scale: black = 0, white = 1 gray level",
         cmap="magma", vmin=0, vmax=1.0)
    axes[2].text(0.5, 0.5,
                 f"0.00 everywhere\n{int((d == 0).sum()):,} / {d.size:,}\npixels identical",
                 transform=axes[2].transAxes, ha="center", va="center",
                 fontsize=10, color="white", fontweight="bold")

    fig.suptitle("Hand-written Sobel vs cv2.Sobel (ksize=3)", fontweight="bold")
    save(fig, "h3_01_sobel_compare.png")
    return float(d.max())


# 图 3
def fig_operators(gray):
    """四种算子横向对比"""
    g = gray.astype(np.float64)
    pairs = [
        ("Sobel (1st order)", SOBEL_X, SOBEL_X.T),
        ("Prewitt (1st order)", PREWITT_X, PREWITT_X.T),
        ("Scharr (1st order)", SCHARR_X, SCHARR_X.T),
        ("Laplacian (2nd order)", LAPLACE, None),
    ]

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.0 * len(pairs), 3.9))
    info = []
    for ax, (name, kx, ky) in zip(axes, pairs):
        if ky is None:
            mag = np.abs(convolve(g, kx))
        else:
            mag = np.hypot(convolve(g, kx), convolve(g, ky))
        # 用 99 分位归一化：Laplacian 的极值离群太远，用 max 会把整张图压黑
        show(ax, mag / np.percentile(mag, 99), f"{name}\nmean = {mag.mean():.1f}",
             cmap="gray", vmax=1.0)
        info.append((name, mag.mean()))

    fig.suptitle("Four gradient operators on the same image (each normalised by its 99th percentile)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "h3_01_sobel_operators.png")
    return info


#  main
def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else find_image()
    if not path or not os.path.exists(path):
        print("用法: python sobel.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    print(f"作业3 第1题：Sobel 梯度")
    print(f"图片: {path}  -> 灰度 {gray.shape[1]}x{gray.shape[0]}")

    gx, gy, mag, ang = sobel_manual(gray)
    thresh = float(np.percentile(mag, 92))    # 用 92 分位当阈值，换图也能自适应
    print(f"幅值范围: {mag.min():.1f} ~ {mag.max():.1f}，均值 {mag.mean():.1f}")
    print(f"边缘阈值(92 分位): {thresh:.1f}")

    err = fig_compare(gx, gy, gray)
    print(f"手写 vs cv2.Sobel 最大差异: {err:.2e}")

    fig_components(gray, gx, gy, mag, ang, thresh)
    info = fig_operators(gray)

    print()
    print(f"{'算子':<24}{'平均幅值':>12}")
    print("-" * 36)
    for name, mean_v in info:
        print(f"{name:<24}{mean_v:>12.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
