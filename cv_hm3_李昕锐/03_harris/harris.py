#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
作业3.3
题目要求
  手动实现 Harris 角点检测算法
    (1) 允许调用 opencv 库函数
    (2) 可视化展示角点检测结果

本代码；
1. Sobel 求 Ix、Iy
2. 由 Ix、Iy 构造成结构张量 M 的三个分量：Ixx、Iyy、Ixy（高斯加权求和）
3. 响应 R = det(M) - k·trace(M)²
4. 阈值 + 非极大值抑制，得到角点
5. 在图上标出角点，并对比不同阈值 / 不同 k 的影响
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


# ---------------------------------------------------------------- 响应函数
def harris_response(gray, k=0.04, win=3, sigma=1.5):
    """
    算 Harris 响应 R，同时返回 Ix、Iy 便于观察

    结构张量：M = [[Σw·Ix², Σw·Ix·Iy],
                   [Σw·Ix·Iy, Σw·Iy²]]
    窗口求和用高斯加权，w 就是那个高斯核
    """
    g = gray.astype(np.float64)
    ix = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    iy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)

    ixx = cv2.GaussianBlur(ix * ix, (win, win), sigma)     # Σ w·Ix²
    iyy = cv2.GaussianBlur(iy * iy, (win, win), sigma)     # Σ w·Iy²
    ixy = cv2.GaussianBlur(ix * iy, (win, win), sigma)     # Σ w·Ix·Iy

    det = ixx * iyy - ixy * ixy                            # 行列式 λ1·λ2
    trace = ixx + iyy                                      # 迹 λ1+λ2
    r = det - k * trace * trace                            # R = det - k·tr²
    return r, ix, iy


def detect_corners(r, ratio=0.01):
    """
    响应图 -> 角点坐标

    先取 R > ratio·max(R) 的点，再做 3×3 局部极大抑制，
    最后用连通域取质心，保证一个角点只留一个坐标
    """
    thresh = ratio * r.max()
    dilated = cv2.dilate(r, np.ones((3, 3), np.uint8))
    peaks = (r >= dilated) & (r > thresh)

    n, _, _, centroids = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    pts = [(int(round(c[0])), int(round(c[1]))) for c in centroids[1:]]
    return pts, thresh


def draw_corners(img_bgr, pts, color=(0, 0, 255), radius=3):
    """在原图副本上画角点"""
    out = img_bgr.copy()
    for x, y in pts:
        cv2.circle(out, (x, y), radius, color, 1, cv2.LINE_AA)
    return out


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
def fig_detect(img, gray, r, pts, thresh):
    """四联图：原图 / 响应 R / 阈值掩码 / 标出角点"""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))

    show(axes[0, 0], img[:, :, ::-1], "original")

    # R 有正有负、动态范围上十亿，线性色标必然一片白 → 用对称对数色标
    m = np.percentile(np.abs(r), 99.5)
    norm = matplotlib.colors.SymLogNorm(linthresh=max(thresh, 1.0), vmin=-m, vmax=m)
    im = axes[0, 1].imshow(r, cmap="RdBu_r", norm=norm)
    axes[0, 1].set_title(f"Harris response R = det(M) - k·tr(M)^2\n"
                         f"symlog scale, red = positive corner response", fontsize=9)
    axes[0, 1].axis("off")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.03)

    show(axes[1, 0], (r > thresh), f"R > {thresh:.2e}\n"
                                   f"({(r > thresh).mean()*100:.2f}% pixels)", cmap="gray")

    show(axes[1, 1], draw_corners(img, pts)[:, :, ::-1],
         f"detected corners: {len(pts)}\n(circle = one per corner)")

    fig.suptitle("Harris corner detection — hand-written response + NMS", fontweight="bold")
    fig.tight_layout()
    return save(fig, "h3_03_harris_detect.png")


# 图 2
def fig_thresholds(img, r):
    """阈值比例的影响"""
    ratios = [0.001, 0.01, 0.05, 0.2]
    fig, axes = plt.subplots(1, len(ratios), figsize=(4.0 * len(ratios), 3.6))
    info = []
    for ax, ratio in zip(axes, ratios):
        pts, thresh = detect_corners(r, ratio)
        show(ax, draw_corners(img, pts)[:, :, ::-1],
             f"ratio = {ratio*100:.1f}% of max\n{len(pts)} corners")
        info.append((ratio, len(pts)))
    fig.suptitle("Effect of threshold — higher ratio keeps only the strongest corners",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "h3_03_harris_thresholds.png")
    return info


# 图 3
def fig_k(img, gray):
    """参数 k 的影响（k 越大，角点判定越严格）"""
    ks = [0.01, 0.04, 0.1]
    fig, axes = plt.subplots(1, len(ks), figsize=(4.4 * len(ks), 3.8))
    info = []
    for ax, k in zip(axes, ks):
        r, _, _ = harris_response(gray, k=k)
        pts, _ = detect_corners(r, ratio=0.01)
        show(ax, draw_corners(img, pts)[:, :, ::-1], f"k = {k}\n{len(pts)} corners")
        info.append((k, len(pts)))
    fig.suptitle("Effect of k — standard value is 0.04", fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "h3_03_harris_k.png")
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
        print("用法: python harris.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    print("作业3 第3题：手动实现 Harris 角点检测")
    print(f"图片: {path}  -> 灰度 {gray.shape[1]}x{gray.shape[0]}")

    r, ix, iy = harris_response(gray)
    print(f"响应 R: min = {r.min():.3e}, max = {r.max():.3e}")

    pts, thresh = detect_corners(r, ratio=0.01)
    print(f"阈值 (1% of max): {thresh:.3e}")
    print(f"检出角点: {len(pts)} 个")

    fig_detect(img, gray, r, pts, thresh)

    info = fig_thresholds(img, r)
    print()
    print(f"{'阈值比例':>10}{'角点数':>10}")
    print("-" * 20)
    for ratio, n in info:
        print(f"{ratio*100:>9.1f}%{n:>10}")

    info_k = fig_k(img, gray)
    print()
    print(f"{'k':>8}{'角点数':>10}")
    print("-" * 18)
    for k, n in info_k:
        print(f"{k:>8.2f}{n:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
