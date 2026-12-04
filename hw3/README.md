# Homework 3 — Edge & Corner Detection

## 项目结构

`images/`：存放原始测试图像。
`results/`：存放各算法生成的可视化结果。
`sobel.py`：Sobel 梯度算子。
`canny.py`：Canny 边缘检测。
`harris.py`：Harris 角点检测。
`histogram.py`：直方图均衡化。
`README.md`：项目说明文档。

## 代码说明

### Sobel 算子

`load_image()`：读取测试图像并转换为灰度矩阵。
`convolution()`：使用 NumPy 实现滑窗滤波及边界填充。
`sobel()`：计算 x、y 方向的梯度及梯度幅值。
`visualize()`：展示并保存梯度计算结果。

### Canny 边缘检测

复用 `sobel.py` 中的图像读取和梯度计算函数。

`nms()`：通过四方向量化实现非极大值抑制。
`double_threshold()`：通过双阈值将像素划分为强边缘、弱边缘和非边缘。
`hysteresis()`：使用多源 BFS 和八邻域搜索完成边缘连接。
`canny()`：整合高斯滤波、梯度计算、NMS、双阈值检测和边缘连接。

同时使用 OpenCV 的 Canny 函数进行结果对比。

### Harris 角点检测

`harris()`：计算梯度乘积，通过高斯加权构建结构张量，并计算 Harris 响应值。
`harris_nms()`：通过相对阈值和局部极大值筛选角点。

最终在原始图像上使用红色圆点标记检测到的角点。

### 直方图均衡化

实现图像对比度增强。