#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
作业3.4
题目要求
  手动实现直方图均衡化，可视化结果

本代码；
1. 统计灰度直方图
2. 求累积分布 CDF，归一化成映射表 LUT
3. 用 LUT 把每个灰度值映射成新值（这一步就是"均衡化"）
4. 与 cv2.equalizeHist 对照验证
5. 演示彩色图怎么做（对 HSV 的 V 通道做，才不会偏色）
6. 演示低对比度图像增强（均衡化真正的用武之地）
7. 输出 3 张图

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


# ---------------------------------------------------------------- 核心
def histogram(gray):
    """统计 0~255 每个灰度出现多少次"""
    return np.bincount(gray.ravel(), minlength=256).astype(np.float64)


def build_lut(gray):
    """
    由直方图算出映射表 LUT：输入灰度 -> 输出灰度

    公式：s_k = round( (cdf(k) - cdf_min) / (N - cdf_min) * 255 )

    减掉 cdf_min 是为了让"最暗的那个有效灰度"映射到 0，
    否则整张图会整体偏亮（OpenCV 的 equalizeHist 也是这么做的）。
    """
    hist = histogram(gray)
    cdf = np.cumsum(hist)
    n = gray.size

    nonzero = hist > 0
    cdf_min = cdf[nonzero].min() if nonzero.any() else 0.0

    lut = (cdf - cdf_min) / max(n - cdf_min, 1.0) * 255.0
    return np.clip(np.round(lut), 0, 255).astype(np.uint8), hist, cdf


def equalize_gray(gray):
    """均衡化 = 查表（不是逐像素算，这才是正确做法）"""
    lut, hist, cdf = build_lut(gray)
    return lut[gray], lut, hist, cdf


def equalize_color_v(img_bgr):
    """彩色图：只对 HSV 的 V（亮度）通道做，色相和饱和度不动 → 不偏色"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v, lut, hist, cdf = equalize_gray(hsv[:, :, 2])
    hsv[:, :, 2] = v
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), hist, cdf


def equalize_color_bgr(img_bgr):
    """反面教材：三个通道各自独立均衡化 → 颜色比例被破坏 → 偏色"""
    out = np.zeros_like(img_bgr)
    for c in range(3):
        out[:, :, c], _, _, _ = equalize_gray(img_bgr[:, :, c])
    return out


def to_gray(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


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


def _hist_panel(ax, hist, title, color="#1f77b4"):
    ax.bar(np.arange(256), hist, width=1.0, color=color)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 255)
    ax.set_yticks([])
    ax.grid(alpha=0.25)


# 图 1
def fig_gray(img, gray, eq, lut, hist0, hist1, cdf):
    """灰度均衡化全流程"""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4))

    show(axes[0, 0], gray, "original (gray)", cmap="gray")
    show(axes[0, 1], eq, "after equalisation", cmap="gray")

    axes[0, 2].plot(lut, color="#d62728", lw=1.6, label="mapping LUT")
    axes[0, 2].plot([0, 255], [0, 255], "--", color="grey", lw=1, label="identity")
    axes[0, 2].set_title("mapping curve: input -> output")
    axes[0, 2].set_xlabel("input intensity")
    axes[0, 2].set_ylabel("output intensity")
    axes[0, 2].legend(fontsize=7)
    axes[0, 2].grid(alpha=0.3)

    _hist_panel(axes[1, 0], hist0, f"histogram before\nmean = {gray.mean():.1f}, "
                                  f"std = {gray.std():.1f}")
    _hist_panel(axes[1, 1], hist1, f"histogram after\nmean = {eq.mean():.1f}, "
                                  f"std = {eq.std():.1f}", color="#ff7f0e")

    axes[1, 2].plot(cdf / cdf[-1], color="#2ca02c", lw=1.6)
    axes[1, 2].set_title("CDF (normalised) — this is the mapping source")
    axes[1, 2].set_xlabel("input intensity")
    axes[1, 2].set_xlim(0, 255)
    axes[1, 2].grid(alpha=0.3)

    fig.suptitle("Histogram equalisation — hand-written (hist -> cdf -> LUT)",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "h3_04_hist_gray.png")


# 图 2
def fig_color(img):
    """彩色图：对 V 通道 vs 对 BGR 各通道"""
    eq_v, _, _ = equalize_color_v(img)
    eq_bgr = equalize_color_bgr(img)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    show(axes[0], img[:, :, ::-1], "original")
    show(axes[1], eq_v[:, :, ::-1], "equalise V channel only\n(HSV -> V -> back) : colour kept")
    show(axes[2], eq_bgr[:, :, ::-1], "equalise B,G,R separately\n: colour cast!")
    fig.suptitle("Colour images — which channel to equalise?", fontweight="bold")
    fig.tight_layout()
    return save(fig, "h3_04_hist_color.png")


# 图 3
def fig_low_contrast(gray):
    """把对比度压扁再均衡化 —— 均衡化真正的用武之地"""
    low = np.clip(128 + 0.25 * (gray.astype(np.float64) - 128), 0, 255).astype(np.uint8)
    eq, lut, hist0, cdf0 = equalize_gray(low)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    show(axes[0, 0], low, f"low-contrast input\nstd = {low.std():.1f}", cmap="gray")
    _hist_panel(axes[1, 0], hist0, "its histogram — squeezed into a narrow band")
    show(axes[0, 1], eq, f"after equalisation\nstd = {eq.std():.1f}", cmap="gray")
    _hist_panel(axes[1, 1], histogram(eq), "histogram after — spread over the full range",
                color="#ff7f0e")

    fig.suptitle("Why equalisation matters: recovering a low-contrast image", fontweight="bold")
    fig.tight_layout()
    return save(fig, "h3_04_hist_lowcontrast.png"), low, eq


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
        print("用法: python histogram.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    gray = to_gray(img)
    print("作业3 第4题：手动实现直方图均衡化")
    print(f"图片: {path}  -> 灰度 {gray.shape[1]}x{gray.shape[0]}")

    eq, lut, hist0, cdf = equalize_gray(gray)
    print(f"原图:  均值 {gray.mean():.2f}, 标准差 {gray.std():.2f}, "
          f"灰度范围 {gray.min()}~{gray.max()}")
    print(f"均衡后: 均值 {eq.mean():.2f}, 标准差 {eq.std():.2f}, "
          f"灰度范围 {eq.min()}~{eq.max()}")

    # 与 OpenCV 对照（只用来验证，实现里没有调用 equalizeHist）
    ref = cv2.equalizeHist(gray)
    d = np.abs(eq.astype(int) - ref.astype(int))
    print(f"与 cv2.equalizeHist 最大差异: {d.max()} 个灰度级, "
          f"不同的像素 {int((d > 0).sum())} / {d.size}")

    fig_gray(img, gray, eq, lut, hist0, histogram(eq), cdf)
    fig_color(img)
    fig_low_contrast(gray)

    print()
    print(f"{'图像':<18}{'均值':>8}{'标准差':>10}{'灰度范围':>12}")
    print("-" * 48)
    low = np.clip(128 + 0.25 * (gray.astype(np.float64) - 128), 0, 255).astype(np.uint8)
    low_eq, _, _, _ = equalize_gray(low)
    for name, im in [("原图", gray), ("原图均衡化", eq), ("低对比度", low), ("低对比度均衡化", low_eq)]:
        print(f"{name:<18}{im.mean():>8.1f}{im.std():>10.1f}"
              f"{str(im.min()) + '~' + str(im.max()):>12}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
