"""图片读写、归一化和结果可视化"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "images"
RESULT_DIR = ROOT / "results"

# Sobel 一阶微分算子
SOBEL_X = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
], dtype=np.float32)

SOBEL_Y = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
], dtype=np.float32)


def imread(path, flags=cv2.IMREAD_GRAYSCALE):
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    return img


def imwrite(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(suffix, img)
    buf.tofile(str(path))
    print(f"[保存] {path}")


def to_uint8(img):
    """把任意范围的浮点图线性拉伸到 0~255"""
    img = np.asarray(img, dtype=np.float32)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def abs_to_uint8(img):
    """显示梯度等有正有负的结果"""
    return to_uint8(np.abs(img))


def show_images(images, titles, save_path=None, cols=3, figsize=None, cmap="gray"):
    """把多张图排成网格显示或保存"""
    if len(images) != len(titles):
        raise ValueError("images 和 titles 数量必须一致")

    n = len(images)
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    if figsize is None:
        figsize = (4.2 * cols, 3.8 * rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, img, title in zip(axes.ravel(), images, titles):
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
