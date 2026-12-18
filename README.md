# homework3：边缘检测与角点检测（OpenCV）

XJTU Robocup vision group homework3。四道题均为**手动实现算法核心流程**（允许调用 opencv 库函数），并用 matplotlib 可视化结果。

## 环境

- Python 3
- opencv-python（cv2）、numpy、matplotlib

## 代码结构

```
hw3_cv2/
├── 1.py                第1题：Sobel 梯度算子滤波
├── 2.py                第2题：Canny 边缘检测（手动实现五步）
├── 3.py                第3题：Harris 角点检测（手动实现）
├── 4.py                第4题：直方图均衡化（手动实现）
├── lena.jpg            测试图像
├── sobel_result.png    第1题结果图
├── canny_result.png    第2题结果图
├── harris_result.png   第3题结果图
└── equalize_result.png 第4题结果图
```

## 各题说明

### 1.py — Sobel 梯度算子

- 手动定义 Sobel X/Y 核（平滑向量 [1,2,1] 与差分向量 [-1,0,1] 的外积），用 `cv2.filter2D` 卷积滤波
- 计算梯度幅值 `sqrt(Gx²+Gy²)` 与方向 `arctan2(Gy,Gx)`
- 位深使用 `CV_32F` 保留负梯度；与 `cv2.Sobel` 对比最大差值为 0
- 可视化：原图 | 灰度图 | Gx | Gy | 幅值 | 方向（hsv 色环）

### 2.py — Canny 边缘检测

手动实现完整五步，每步一个函数：

1. `gaussian_blur`：高斯滤波降噪（`cv2.GaussianBlur`）
2. `compute_gradient`：Sobel 梯度幅值与方向
3. `non_maximum_suppression`：梯度方向量化到 4 个方向，沿方向只保留局部最大值，边缘细化为 1 像素
4. `double_threshold`：≥高阈值→强边缘(255)，介于两阈值→弱边缘(75)，其余丢弃
5. `edge_tracking`：BFS 从强边缘向 8 邻域扩散吸收弱边缘（滞后阈值）

- 可视化每一步的中间结果；与 `cv2.Canny(..., L2gradient=True)` 对比，差异约 14%（OpenCV 的 NMS 使用亚像素插值）

### 3.py — Harris 角点检测

1. Sobel 求梯度 Ix、Iy
2. 结构张量：Ix²、Ix·Iy、Iy² 高斯加权 → Sxx、Sxy、Syy
3. 响应函数 R = det(M) − k·trace(M)²（k=0.04，float64 计算避免大数相减精度损失）
4. 阈值化（1%×最大响应）+ 局部窗口非极大值抑制筛选角点

- 可视化：原图 | Ix | Iy | 响应图 | 手动角点标记 | cv2.cornerHarris 对比
- 本图检出 1419 个角点（角点数量取决于图像纹理与阈值参数）

### 4.py — 直方图均衡化

- 统计 256 级直方图 → 累计分布 CDF → 归一化映射表（减去 `cdf_min` 使最暗像素映射到 0）→ 查表映射
- 与 `cv2.equalizeHist` 结果逐像素一致（0 差异）
- 可视化：均衡化前后图像与直方图对比；对比度 std 由 47.8 提升至 73.6

## 运行方式

```bash
python3 1.py   # 依次运行 1~4
python3 2.py
python3 3.py
python3 4.py
```

每个脚本会弹出 matplotlib 窗口显示结果，同时将结果图保存为对应的 `*_result.png`。
