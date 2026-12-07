# 图像处理算法作业

本项目实现四项图像处理任务，使用 Python、NumPy、OpenCV 和 Matplotlib。

## 一、任务内容

1. **Sobel 梯度算子**：分别计算水平和垂直方向梯度，并合成梯度幅值。
2. **手动 Canny 边缘检测**：实现高斯平滑、Sobel 梯度、非极大值抑制、双阈值和滞后边缘连接。没有调用 `cv2.Canny()`。
3. **手动 Harris 角点检测**：实现图像梯度、结构张量、Harris 响应值和局部极大值筛选。没有调用 `cv2.cornerHarris()`。
4. **手动直方图均衡化**：手动统计灰度直方图、计算累积分布函数并建立灰度映射表。没有调用 `cv2.equalizeHist()`。

## 二、项目结构

```text
cv_image_processing_homework/
├── algorithms.py       # 四种算法的核心实现，包含详细注释
├── main.py             # 主程序：读取图片、调用算法、保存可视化结果
├── requirements.txt    # Python 依赖
├── README.md           # 项目说明和运行方法
├── images/             # 放置输入图片（需要自己创建）
└── outputs/            # 程序自动生成的结果图片
```

## 三、运行环境

建议 Python 3.10 或更高版本。Linux / Ubuntu、Windows 均可。

## 四、安装依赖

在项目根目录打开终端：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果已经有课程项目的 `.venv` 虚拟环境并且依赖已安装，可以直接激活原环境，不必重复创建。

## 五、准备测试图片

在项目根目录创建 `images` 文件夹，把一张清晰、包含边缘和角点的图片放进去，例如：

```text
images/test.jpg
```

建议选择建筑、街景、书本封面或棋盘格等图片。路径中尽量不要包含空格和特殊字符。

## 六、运行程序

确保终端当前目录是项目根目录，并且虚拟环境已激活：

```bash
python main.py --image images/test.jpg
```

运行成功后，程序会在 `outputs/` 中生成结果图。

## 七、输出文件说明

| 文件名 | 内容 |
|---|---|
| `01_sobel.png` | Sobel 梯度幅值图 |
| `01_sobel_compare.png` | 原图与 Sobel 结果对比 |
| `02_canny.png` | 手动 Canny 最终边缘图 |
| `02_canny_nms.png` | Canny 非极大值抑制结果 |
| `02_canny_compare.png` | 原图与 Canny 结果对比 |
| `03_harris.png` | 在原图上标记 Harris 角点 |
| `03_harris_response.png` | Harris 响应值可视化 |
| `04_hist_equalization.png` | 直方图均衡化后的灰度图 |
| `04_histograms.png` | 均衡化前后直方图对比 |
| `04_hist_equalization_compare.png` | 均衡化前后图像对比 |

## 八、算法说明

### 1. Sobel

Sobel 使用两个 3×3 卷积核计算 x、y 方向梯度：

\[
G_x = I * K_x, \quad G_y = I * K_y
\]

梯度幅值：

\[
G = \sqrt{G_x^2 + G_y^2}
\]

梯度幅值越大，通常说明该处灰度变化越明显，也就越可能处于边缘位置。

### 2. Canny

本项目按以下顺序实现：

1. 高斯平滑：降低噪声。
2. 梯度计算：得到梯度幅值和方向。
3. 非极大值抑制：沿梯度方向比较邻域，只保留局部最大值，使边缘变细。
4. 双阈值：将像素划分为强边缘、弱边缘和非边缘。
5. 滞后连接：弱边缘只有在 8 邻域内与强边缘连通时才保留。

### 3. Harris

先计算图像梯度，再在局部窗口中累加梯度乘积，形成结构张量：

\[
M = \begin{bmatrix}
\sum I_x^2 & \sum I_x I_y \\
\sum I_x I_y & \sum I_y^2
\end{bmatrix}
\]

Harris 响应：

\[
R = \det(M) - k(\operatorname{trace}(M))^2
\]

本程序使用相对阈值和局部极大值抑制筛选角点。

### 4. 直方图均衡化

统计灰度级频数，计算累积分布函数 CDF，再根据 CDF 建立灰度映射表。均衡化通常能改善对比度偏低图像的灰度分布，但不保证所有图像都变得更好看。


