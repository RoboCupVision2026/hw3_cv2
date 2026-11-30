# Homework 3 · 图像增强、边缘与角点检测

四个 Python 脚本分别完成 [课件](cv2.pptx) 第 35–37 页的实验。Sobel 和 Canny 使用同一张摄影师灰度图，便于对照梯度响应与最终边缘。Harris 使用棋盘格检验角点位置，直方图均衡化使用降低了对比度的摄影师图。

## 代码结构

| 文件 | 主要函数与职责 |
| --- | --- |
| [sobel.py](sobel.py) | `convolution` 逐像素计算邻域与核的加权和。`sobel` 用两个 3×3 核计算水平、垂直梯度及其合成幅值。 |
| [canny.py](canny.py) | `canny` 完成高斯平滑和梯度计算，再调用 `non_maximum_suppression` 细化边缘、调用 `hysteresis_threshold` 追踪与强边缘八连通的弱边缘。 |
| [harris.py](harris.py) | `harris` 对梯度乘积做高斯加权，计算角点响应。`non_maximum_suppression` 筛选局部峰值，`draw_corners` 将检测位置标为红点。 |
| [histogram.py](histogram.py) | `histogram` 统计 256 个灰度级的像素数。`equalize_histogram` 根据累计分布生成映射表，再逐像素替换灰度值。 |

## 运行

在本目录执行以下命令。两张示例图都来自 `skimage.data`，四个脚本可以单独运行。每幅图会先保存到 `results/`，再显示在窗口中。

```bash
python3 -m pip install numpy matplotlib scikit-image opencv-python
python3 sobel.py
python3 canny.py
python3 harris.py
python3 histogram.py
```

在无图形界面的终端运行时，可先执行 `export MPLBACKEND=Agg`，直接查看保存的 PNG。

## 实验结果

### 1. Sobel 梯度

右上图显示水平梯度的绝对值，突出了背景立柱等接近竖直的轮廓。左下图显示垂直梯度的绝对值，地平线更明显。右下图按 `sqrt(Ix² + Iy²)` 合并两个分量，三脚架的斜边也清晰可见。

![原图、水平梯度绝对值、垂直梯度绝对值与合成幅值](results/sobel.png)

### 2. Canny 边缘检测

上排依次是原图、5×5 高斯平滑结果（σ = 1.4）和梯度幅值。下排左图沿梯度方向保留局部峰值，人物轮廓变细。下排右图使用低阈值 50 和高阈值 150 连接边缘，保留了人物和三脚架的轮廓，草地中的细碎响应大多消失。本图最终检出 6,395 个边缘像素。

![Canny 的原图、高斯平滑、梯度幅值、非极大值抑制和最终边缘](results/canny.png)

### 3. Harris 角点与窗口大小

中图显示 5×5 梯度加权窗口下的 Harris 响应，右图将筛选出的角点标在原图上。棋盘内部有 7×7 个交叉点，红点覆盖了全部 49 个位置。

![棋盘格原图、Harris 响应与红色角点标记](results/harris.png)

将加权窗口分别设为 3×3、5×5 和 9×9，保持响应系数 0.04、阈值比例 1% 和抑制邻域 7×7 相同。三个窗口的最大响应约为 1.55、2.14 和 2.49，均检出 49 个角点。扩大窗口后，有更多邻近像素参与梯度统计，而棋盘上相邻的交叉点仍各自形成独立峰值。

![三个窗口下的角点标记与检测数量对照](results/harris_windows.png)

### 4. 直方图均衡化

先用 `0.4 × 灰度值 + 60` 压缩原图对比度，再对这张低对比度图做均衡化。下排直方图的横轴是灰度值，纵轴是像素数。均衡化将实际灰度范围从 60–162 扩展到 0–255，人物外套和天空之间的明暗差别增大。输入只有 103 个灰度级，离散映射后仍有空档。

![低对比度输入、均衡化输出及各自的灰度直方图](results/histogram.png)
