# 代码结构

```
homework3/
├── README.md
├── requirements.txt          依赖：numpy、opencv-python、matplotlib
├── make_test_images.py       生成 data/ 下的测试图
├── src/
│   ├── common.py             四题共用的函数
│   ├── task1_sobel.py        第 1 题：Sobel 梯度算子
│   ├── task2_canny.py        第 2 题：Canny 边缘检测
│   ├── task3_harris.py       第 3 题：Harris 角点检测
│   └── task4_histeq.py       第 4 题：直方图均衡化
├── data/                     输入图片，四个脚本默认读 xjtu_gate.png
│   ├── xjtu_gate.png
│   ├── test_image.png
│   └── low_contrast.png
└── results/                  四题的可视化结果图
    ├── task1_sobel.png
    ├── task2_canny.png
    ├── task3_harris.png
    └── task4_histeq.png
```

## src/common.py

四题共用。

- `setup_plot()`：中文字体、负号、dpi 的绘图设置
- `convolve2d(image, kernel, border)`：手写二维卷积，补边后逐点相乘求和
- `gaussian_kernel(size, sigma)`：生成归一化的高斯核
- `sobel_gradient(gray)`：手写 Sobel，返回 Gx、Gy、幅值、方向（方向取模 180）
- `to_uint8(arr)`：浮点结果归一化到 0~255，用于显示

## src/task1_sobel.py

- `main()`：读图 → 调 `sobel_gradient` 求 Gx/Gy/幅值/方向 → 与 `cv2.Sobel` 对照 → 存 `results/task1_sobel.png`

## src/task2_canny.py

- `non_max_suppression(magnitude, angle)`：方向归为 0/45/90/135，沿梯度方向比邻居，保留局部极大
- `double_threshold(nms, low, high)`：分为强边缘、弱边缘、非边缘三档
- `hysteresis(img)`：弱边缘 8 邻域连到强边缘才保留，反复扫描到无变化
- `canny_manual(gray, sigma, low_ratio, high_ratio)`：滤波 → 梯度 → NMS → 双阈值 → 连接，返回每步中间结果
- `main()`：读图 → 调用上述流程 → 画各步中间图 → 存 `results/task2_canny.png`

## src/task3_harris.py

- `harris_response(gray, k, window_size, sigma)`：Sobel 求 Ix/Iy，高斯窗口加权得 A/B/C，算 `R = (AC−B²) − k(A+C)²`
- `find_corners(R, ratio, neighborhood)`：按比例取阈值，再做 5×5 邻域非极大抑制
- `main()`：读图 → 算响应和角点 → 在原图标出 → 存 `results/task3_harris.png`

## src/task4_histeq.py

- `histogram_equalization(gray)`：直方图 → PDF → CDF → `lut = round(255×CDF)` → 查找表替换，返回均衡图、直方图、映射表
- `main()`：读图 → 均衡化 → 画前后图片、直方图、映射曲线 → 存 `results/task4_histeq.png`

## make_test_images.py

生成 `data/` 下的棋盘格图和低对比度图。
