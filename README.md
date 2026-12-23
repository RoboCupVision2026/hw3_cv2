# CV2 边缘检测、角点检测与直方图均衡化

朱大为 · RoboCup 视觉组

## 运行方法

在本目录打开终端，使用安装了 NumPy、OpenCV 和 Matplotlib 的 Python 3 环境。四个脚本可以独立运行。运行后图片保存在当前目录，关闭图窗即可结束程序。

```bash
python task1_sobel.py
python task2_canny.py
python task3_corner_detection.py
python task4.py
```

## 文件与结果

| 脚本 | 输入 | 输出 |
| --- | --- | --- |
| [task1_sobel.py](task1_sobel.py) | original.png | [Sobel 梯度](sobel_compare.png) |
| [task2_canny.py](task2_canny.py) | original.png | [抑制前后](canny_nms_compare.png)、[边缘对比](canny_compare.png)、[二值边缘图](canny_edges.png) |
| [task3_corner_detection.py](task3_corner_detection.py) | harris.jpg | [窗口对比](harris_window_comparison.png)、[OpenCV 对比](harris_opencv.png) |
| [task4.py](task4.py) | original.png | [均衡化前后及灰度直方图](equalization_result.png) |

### 1. Sobel 梯度

用两个 3×3 核计算横向和纵向梯度，保留正负号，再用平方和的平方根计算幅值。显示时对两个方向分别取绝对值。三幅梯度图共用幅值的第 99 百分位作为亮度上限，便于观察细节。

### 2. Canny 边缘检测

先用 5×5 高斯核平滑图像，再计算梯度。图像行号向下增加，所以 45° 方向比较左上和右下，135° 方向比较右上和左下。沿梯度方向保留局部峰值后，用最大响应的 5% 和 15% 作为低、高阈值。通过栈遍历八邻域，保留与强边缘连通的弱边缘。零响应不参与连接。

OpenCV 对照使用相同的平滑图、阈值和 L2 梯度。两种实现对边缘位置和相等梯度的处理可能不同。

### 3. Harris 角点检测

用梯度乘积构造矩阵 M，计算 R = det(M) − 0.04 × trace(M)²。比较 3×3、5×5 和 7×7 高斯窗口。手写版与 OpenCV 版分别使用各自最大响应的 1% 作为阈值，再在 5×5 邻域内筛选局部峰值。红圈标记整个图像中的响应峰值，包含右下方文字产生的角点。

### 4. 直方图均衡化

统计 256 个灰度级的像素数，累加得到 CDF。减去第一个非零累计值后，将灰度映射到 0～255。单一灰度的图像直接返回原值。前后两幅直方图使用相同的坐标范围。
