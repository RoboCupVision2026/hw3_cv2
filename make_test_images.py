# 生成两张测试图
# python make_test_images.py

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def build_scene():
    # 背景弄成渐变，再画棋盘格、圆、矩形、直线
    # 棋盘格用来测角点，圆和矩形测边缘，渐变背景测直方图均衡
    h, w = 420, 640
    img = np.tile(np.linspace(100, 160, w, dtype=np.uint8), (h, 1))

    cell = 30
    for i in range(6):
        for j in range(6):
            value = 230 if (i + j) % 2 == 0 else 40
            y0, y1 = 40 + i * cell, 40 + (i + 1) * cell
            x0, x1 = 40 + j * cell, 40 + (j + 1) * cell
            img[y0:y1, x0:x1] = value

    cv2.circle(img, (500, 130), 70, 210, -1)
    cv2.rectangle(img, (450, 260), (580, 370), 55, -1)
    cv2.line(img, (380, 60), (380, 380), 180, 2)

    # 加一点噪声，不然高斯滤波那一步看不出效果
    rng = np.random.default_rng(42)
    img = img.astype(np.float64) + rng.normal(0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    scene = build_scene()
    cv2.imwrite(str(DATA / "test_image.png"), scene)

    # 把灰度压到很窄的一段，做成一张发灰的图
    low = np.clip((scene.astype(np.float64) - 128) * 0.18 + 120, 0, 255)
    cv2.imwrite(str(DATA / "low_contrast.png"), low.astype(np.uint8))

    print("已生成:")
    print("  data/test_image.png   shape =", scene.shape)
    print("  data/low_contrast.png 灰度范围 =",
          int(low.min()), "~", int(low.max()))


if __name__ == "__main__":
    main()
