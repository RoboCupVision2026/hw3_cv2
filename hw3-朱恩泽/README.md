# CV 第三次作业 — 朱恩泽

本目录完成 `../cv2.pptx` 最后三页的作业：Sobel 梯度、手动 Canny 边缘检测、手动 Harris 角点检测及手动直方图均衡化。

## 运行

需要 Python 3、NumPy 和 OpenCV（`cv2`）。在本目录执行：

```bash
python3 homework.py
```

脚本生成 `sample.png` 和 `results/` 中的可视化结果。也可用自己的图片：

```bash
python3 homework.py --input /path/to/image.png --output ./custom-results
```

## 代码与结果

- `homework.py`：四项算法、测试图生成与可视化代码。
- `sample.png`：固定随机种子生成的灰度测试图，包含不同方向的边缘和角点。
- `results/01_sobel.png`：原图、水平与垂直梯度、梯度幅值。
- `results/02_canny.png`：高斯滤波、梯度幅值与方向、非极大值抑制、强边缘、八邻域连接结果。
- `results/03_harris.png`：Harris 正响应与角点标记。
- `results/04_harris_windows.png`：3×3、5×5、9×9 结构张量加权窗口的角点对比。
- `results/05_equalization.png`、`results/06_histograms.png`：均衡化前后图像和灰度分布。

## 方法与分析

Sobel 梯度由 `cv2.Sobel` 求得。Canny 用高斯平滑、Sobel 梯度、四方向非极大值抑制和双阈值八邻域搜索手动组成，未调用 `cv2.Canny`。Harris 对 `Ix²`、`Iy²`、`IxIy` 进行窗口加权，计算 `R = det(M) - 0.04·trace(M)²`，再做阈值筛选和 3×3 局部极大值抑制，未调用 `cv2.cornerHarris`。均衡化由灰度直方图和累计分布构造映射，未调用 `cv2.equalizeHist`。

固定其他参数时，示例图上 3×3、5×5、9×9 窗口分别检测到 34、34、30 个角点。大窗口聚合更大邻域内的梯度，通常能减少局部噪声的影响，但可能削弱细小角点并降低定位精度；小窗口定位更局部，也更容易产生细碎响应。角点数不保证随窗口大小严格单调变化。
