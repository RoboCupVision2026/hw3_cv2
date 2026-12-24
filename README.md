# 计算机视觉作业三：图像梯度、边缘检测、角点检测与直方图均衡化

本项目用 Python 对同一张[建筑照片](input.jpg)进行四种处理。Sobel 计算亮度变化，Canny 从这些变化中提取边缘，Harris 寻找多个方向上亮度变化都明显的角点。直方图均衡化则根据整张图片的灰度分布调整对比度。

四个脚本可以独立运行。Canny 和 Harris 各自包含所需的 Sobel 函数，不需要先运行 `sobel.py`。算法的主要步骤均在代码中实现，OpenCV 用于高斯平滑和绘制角点标记。

## 文件与输出

| 任务 | 源代码 | 运行后生成的图片 |
| --- | --- | --- |
| 1. Sobel 梯度计算 | [sobel.py](sobel.py) | [梯度对比图](comparison.png) |
| 2. Canny 边缘检测 | [canny.py](canny.py) | [检测过程](canny_comparison.png)、[二值边缘图](result.png) |
| 3. Harris 角点检测 | [harris.py](harris.py) | [前后对比图](harris_comparison.png)、[原尺寸角点标记图](harris_corners.png) |
| 4. 直方图均衡化 | [histogram_equalization.py](histogram_equalization.py) | [均衡化前后对比图](result_of_histogram_equlization.png) |

## 运行方法

本地运行环境：Ubuntu 22.04、Python 3.10.12、NumPy 2.2.6、OpenCV 4.14.0、Pillow 12.3.0、Matplotlib 3.10.9。

在终端进入本目录。如果已经有安装好上述依赖的 Python 环境，激活该环境后直接运行脚本即可。首次配置时，可以创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-contrib-python Pillow matplotlib
```

将待处理的照片命名为 `input.jpg`，放在四个脚本所在的目录。彩色照片也可以，程序会根据照片的方向信息调整朝向，再转成灰度图进行计算。

按需运行下面任意一条命令，或依次运行全部四条：

```bash
python sobel.py
python canny.py
python harris.py
python histogram_equalization.py
```

程序会把结果保存到脚本所在目录，并在终端打印保存位置，不会弹出绘图窗口。更换图片后再次运行，会覆盖对应的同名结果图。代码中使用了逐像素循环，处理较大图片时需要等待一段时间。

## 1. Sobel 梯度计算

`sobel(gray)` 先复制图像最外侧的像素，在四周各填充一圈，使边界像素也能取到 3 × 3 的邻域。随后将每个邻域与下面两个 Sobel 核分别逐元素相乘并求和，得到水平和垂直方向的梯度分量。

```text
      Gx                 Gy
  -1   0   1         -1  -2  -1
  -2   0   2          0   0   0
  -1   0   1          1   2   1
```

函数返回 `sobel_x`、`sobel_y` 和梯度幅值 `magnitude`，其中 `magnitude = sqrt(sobel_x² + sobel_y²)`。计算时保留梯度的正负号，显示两个方向的分量时才取绝对值。

对比图从左到右、从上到下依次为原灰度图、X 方向梯度绝对值、Y 方向梯度绝对值和梯度幅值。观察建筑轮廓可以看到，左右亮度变化明显的竖直边缘在 X 方向更突出，上下亮度变化明显的水平边缘在 Y 方向更突出。

![Sobel 两个方向的梯度及合成幅值](comparison.png)

## 2. Canny 边缘检测

入口为 `canny(gray, 40, 100, 1.2)`，后三个参数依次是低阈值、高阈值和高斯平滑的标准差。

1. **平滑与求梯度**：使用 5 × 5 的高斯核减小噪声影响，再调用 `sobel()` 计算梯度分量和幅值，用 `arctan2` 求梯度方向。
2. **细化边缘**：`non_maximum_suppression()` 将梯度方向分为 0°、45°、90°、135° 四类，沿对应方向比较当前像素和两侧邻点的梯度幅值，保留局部峰值。
3. **双阈值分类**：细化后的幅值大于等于 100 时标为强边缘，在 40 到 100 之间（含 40、不含 100）时标为弱边缘，其余舍弃。
4. **连接边缘**：`hysteresis()` 用队列从强边缘出发，检查每个像素周围的 8 个邻点。遇到尚未保留的弱边缘，就将它保留并加入队列，继续向外搜索。最终保留的边缘设为白色，其余设为黑色。

对比图上排是原灰度图和梯度幅值，下排是非极大值抑制结果和最终边缘图。比较下排两图，可以看到哪些细线在双阈值筛选和边缘连接后被保留。

![Canny 从梯度幅值到二值边缘的处理过程](canny_comparison.png)

## 3. Harris 角点检测

`harris()` 先调用本文件的 `sobel()` 得到两个方向的梯度分量 Ix、Iy。对 Ix²、Ix·Iy 和 Iy² 分别进行 7 × 7、标准差为 1.5 的高斯平滑，得到 A、B、C。随后计算每个像素的角点响应值：

```text
det = A × C - B²
tr  = A + C
R   = det - k × tr²
```

脚本调用 `harris(gray, 0.04, 0.05, 5)`，三个参数的含义如下：

| 参数 | 当前值 | 作用 |
| --- | ---: | --- |
| `k` | 0.04 | 控制响应公式中减去的 `tr²` 项的权重。 |
| `radio` | 0.05 | 仅将响应值大于全图最大响应值 5% 的像素列为候选点，并不是选取排名前 5% 的像素。 |
| `radius` | 5 | 在候选点上下左右各取 5 个像素，形成最大为 11 × 11 的比较窗口。 |

`non_maximum_suppression()` 保留响应值等于窗口最大值的候选点，返回 `(行, 列)` 坐标。绘制时将坐标换成 OpenCV 使用的 `(列, 行)`，用红圈标记检测出的角点。

![Harris 原灰度图与红圈标记的角点](harris_comparison.png)

## 4. 直方图均衡化

`histogram_equalize(gray)` 根据整张图的灰度分布建立一张映射表，再用这张表替换每个像素的灰度值，不改变像素的位置。

| 数组 | 含义 |
| --- | --- |
| `hist[k]` | 灰度恰好等于 k 的像素个数。 |
| `cdf[k]` | 灰度小于或等于 k 的像素数占总像素数的比例。 |
| `transition[k]` | 灰度 k 对应的新灰度值，由 `int(255 * cdf[k] + 0.5)` 四舍五入得到。 |

例如，如果一张图片中有 60% 的像素灰度不超过 100，则 `cdf[100] = 0.6`，原来灰度为 100 的像素都会变成 153。相同的原灰度始终映射到相同的新灰度，因此均衡化并不要求每个灰度级的像素个数完全相同。

左图是原灰度图，右图是均衡化结果。可以对照树叶的暗部与建筑的亮部，观察明暗差异的变化。

![原灰度图与直方图均衡化结果](result_of_histogram_equlization.png)
