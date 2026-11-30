# 计算机视觉 · homework3

> 课件：`Computer Vision Part 3 — Edge & Corner Detection`（XJTU RoboCup vision group）
> 提交：gitee，代码要有注释，并写 README 说明代码结构


## 目录结构

```text
cv_homework3/
├── README.md
├── requirements.txt
├── images/sample.jpg       测试图片
├── 01_gradient/
│   └── sobel.py            梯度算子（Sobel / Prewitt / Scharr / Laplacian）
├── 02_canny/
│   └── canny.py            手写 Canny（NMS + 双阈值滞后连接）
├── 03_harris/
│   └── harris.py           结构张量 + Harris 响应 + NMS
├── 04_histogram/
│   └── histogram.py        直方图 -> CDF -> LUT，含彩色与低对比度演示
└── output/                 所有生成的图
```

## 实测环境

```text
Ubuntu 26.04 LTS (resolute)  |  WSL2
Python  3.14.4
OpenCV  5.1.0
numpy   2.5.5
matplotlib 3.11.2
```

## 第1题：梯度算子

```bash
~/.venvs/cv/bin/python 01_gradient/sobel.py
```

### 实现了什么

手写 3×3 Sobel 算子并用自写的卷积求梯度

```
Gx = [[-1, 0, 1],        Gy = [[-1, -2, -1],
      [-2, 0, 2],              [ 0,  0,  0],
      [-1, 0, 1]]              [ 1,  2,  1]]
```
### 验证

用 `cv2.Sobel` 作为对照

| 对比 | 最大差异 |
| --- | --- |
| 手写 Gx vs `cv2.Sobel(dx=1)` | 0.00e+00 |
| 手写 Gy vs `cv2.Sobel(dy=1)` | 0.00e+00 |

完全一致，说明算子核和边界处理都写对了。

### 顺带对比了 4 种算子

| 算子 | 阶数 | 平均幅值 | 特点 |
| --- | --- | --- | --- |
| Prewitt | 1 | 36.0 | 权重全 1，最朴素 |
| Sobel | 1 | 48.9 | 中心加权 2，比 Prewitt 抗噪 |
| Scharr | 1 | 199.9 | 权重 3/10/3，旋转对称性更好 |
| Laplacian | 2 | 13.2 | 二阶算子，边缘呈"双线"，对噪声敏感 |

四种算子的响应量级差很多（Laplacian 的均值只有 Sobel 的 1/4），
所以显示时各自除以自己的 99 分位再画，而不是除最大值。

原因：Laplacian 的 `max = 449` 但 `p99 = 116`，极值是中位数的 150 倍（噪声尖峰），
用 max 归一化会把 99% 的像素压到最暗的 1/4 区间，整张图看起来一片黑。
换成 p99 后双线纹理才看得出来。这只是显示层面的缩放，数值本身一个都没改。


### 产出

 `output/h3_01_sobel_components.png` —— 灰度图 / Gx / Gy / 幅值 / 方向 / 二值边缘，六联图
 `output/h3_01_sobel_compare.png` —— 手写 vs `cv2.Sobel` 逐元素对比
 `output/h3_01_sobel_operators.png` —— 四种算子横向对比

## 第2题：手动实现 Canny

```bash
~/.venvs/cv/bin/python 02_canny/canny.py
```

### 四步流程（全部手写）

| 步骤 | 做了什么 | 用到的函数 |
| --- | --- | --- |
| 1. 降噪 | 高斯模糊，压掉噪声引起的假边缘 | `cv2.GaussianBlur` |
| 2. 梯度 | Sobel 求 Gx、Gy → 幅值和方向 | `cv2.Sobel` + `np.hypot/arctan2` |
| 3. NMS | 沿梯度方向只保留局部极大，把粗边缘削成 1px | `non_max_suppression()` |
| 4. 双阈值 | 强边缘直接要，弱边缘只有连到强边缘才要 | `hysteresis()` |

第 1、2 步直接调 OpenCV（题目允许）；第 3、4 步是 Canny 的核心，全部手写。

### NMS 怎么做的

不搞双线性插值，把梯度方向量化成 4 个扇区，和一对邻居比大小：

```python
a = ang % 180          # 0~180，方向相反是同一条边
s0   = (a < 22.5) | (a >= 157.5)     # 比较左右
s45  = (a >= 22.5) & (a < 67.5)      # 比较左上/右下
s90  = (a >= 67.5) & (a < 112.5)     # 比较上下
s135 = (a >= 112.5) & (a < 157.5)    # 比较右上/左下
```

比邻居小就置 0，于是"3 像素宽"的坡变成"1 像素"的线。

### 双阈值为什么要"滞后"

只用单阈值会出现两难：阈值高 → 边缘断成一截截；阈值低 → 满屏噪点。

滞后连接解决了这个矛盾：

 `> high` → 强边缘，确定是边缘
 `low ~ high` → 弱边缘，只有和强边缘 8 连通时才保留
 `< low` → 直接丢掉

用的是"反复膨胀直到不再增长"的写法，等价于对弱边缘做连通域生长：

```python
while True:
    new = (cv2.dilate(out, kernel) > 0) & weak & (out == 0)
    if not new.any():
        break
    out[new] = 255
```

### 和 cv2.Canny 对比

直接拿同一个阈值去调 `cv2.Canny` 是不公平的：它内部用 L1 梯度（`|Gx|+|Gy|`），
手写版用 L2（`sqrt(Gx²+Gy²)`），两者尺度不同——同样的 `low=54, high=136`，
cv2 输出 10.25% 的边缘，手写版只有 4.74%。

所以对比时做了两件事：

1. 同样的预处理：把高斯模糊后的图喂给 `cv2.Canny`（它默认不预平滑）
2. 对齐边缘密度：二分搜索 cv2 的高阈值，让两者边缘像素占比相同

| 对比方式 | IoU（膨胀 1px） |
| --- | --- |
| 同阈值、原图输入 | 46.6% |
| 密度对齐、原图输入 | 63.9% |
| 密度对齐、同样先平滑 | 84.9% |

剩下 15% 的差异来自 L1/L2 梯度、NMS 的边界处理和滞后连接的具体实现。

### 阈值的影响

| low | high | 边缘像素占比 |
| --- | --- | --- |
| 21 | 103 | 6.69% |
| 54 | 136 | 4.74% |
| 117 | 195 | 2.10% |

阈值越高，边缘越少越干净，但弱边缘（低对比度物体的轮廓）会被丢掉。

### 产出

 `output/h3_02_canny_pipeline.png` —— 六个中间步骤：原图 → 模糊 → 幅值 → NMS → 双阈值（红强黄弱）→ 最终
 `output/h3_02_canny_compare.png` —— 与 `cv2.Canny` 对比 + 重合度
 `output/h3_02_canny_thresholds.png` —— 三组阈值的效果

## 第3题：手动实现 Harris 角点检测

```bash
~/.venvs/cv/bin/python 03_harris/harris.py
```

### 三步核心

```python
ixx = cv2.GaussianBlur(ix * ix, ...)     # ① 结构张量的三个分量
iyy = cv2.GaussianBlur(iy * iy, ...)
ixy = cv2.GaussianBlur(ix * iy, ...)

det   = ixx * iyy - ixy * ixy            # ② 行列式 = λ1·λ2
trace = ixx + iyy                        #    迹 = λ1 + λ2

R = det - k * trace * trace              # ③ Harris 1988 的响应函数
```

`GaussianBlur` 在这里不是"模糊"，而是窗口加权求和（`Σ w·(·)`）。

### 为什么 R 能区分平坦/边缘/角点

结构张量 `M = [[ixx, ixy], [ixy, iyy]]` 的两个特征值表示"各方向梯度能量"：

| 情况 | λ1 | λ2 | R | 几何图像 |
| --- | --- | --- | --- | --- |
| 平坦 | ≈0 | ≈0 | ≈0 | 点 |
| 边缘 | 大 | ≈0 | 负 | 细长椭圆 |
| 角点 | 大 | 大 | 正 | 圆 |

`R = λ1λ2 − k(λ1+λ2)²`：前项要求两个都大，后项惩罚只有一个大。

代码里不真的求特征值`det` 和 `tr` 就是 `λ1λ2` 和 `λ1+λ2`，加减乘即可，省掉开根号。

### 检测流程

阈值（`0.01 × R.max()`）→ 3×3 局部极大抑制 → 连通域取质心。
用 NMS 是因为一个角点周围一整片 R 都很高，不抑制就会重复检出。

### 结果

| 阈值比例 | 角点数 |
| --- | --- |
| 0.1% | 1958 |
| 1% | 596 |
| 5% | 114 |
| 20% | 34 |

| k | 角点数 |
| --- | --- |
| 0.01 | 677 |
| 0.04（标准） | 596 |
| 0.10 | 484 |



### 产出

 `output/h3_03_harris_detect.png` —— 原图 / R 响应 / 阈值掩码 / 596 个角点
 `output/h3_03_harris_thresholds.png` —— 阈值 0.1%~20% 的四档效果
 `output/h3_03_harris_k.png` —— k = 0.01 / 0.04 / 0.10

## 第4题：手动实现直方图均衡化

```bash
~/.venvs/cv/bin/python 04_histogram/histogram.py
```

### 四步

```python
hist = np.bincount(gray.ravel(), minlength=256)      # ① 统计
cdf  = np.cumsum(hist)                               # ② 累积
lut  = round((cdf - cdf_min) / (N - cdf_min) * 255)  # ③ 映射表
out  = lut[gray]                                     # ④ 查表
```

第 ④ 步是关键：均衡化不是逐像素算，而是先用 256 个值建一张 LUT，
再 `lut[gray]` 一次性完成索引——O(1) 查表，比逐像素算快几百倍。

### 为什么要减 `cdf_min`

如果不减，最暗的那个有效灰度会被映射到 `cdf_min/N × 255 > 0`，整张图发白。
减掉它才能让"最暗 → 0"，这也是 `cv2.equalizeHist` 的做法。

### 验证

| 对比 | 结果 |
| --- | --- |
| 与 `cv2.equalizeHist` 最大差异 | 0 个灰度级 |
| 不同的像素 | 0 / 433,200 |

完全一致。

### 彩色图要小心

| 做法 | 效果 |
| --- | --- |
| 转换到 HSV，只均衡化 V 通道 | 亮度变好，颜色不变 |
| 对 B、G、R 分别均衡化 |  严重偏色（番茄酱变青酱） |

原因：三个通道各自的 CDF 不同，独立映射会破坏 R:G:B 的比例，颜色就跑了。

### 低对比度图像才是它的用武之地

把原图对比度压扁到 `96~159`（std 20.9）再均衡化：

| 图像 | 均值 | 标准差 | 灰度范围 |
| --- | --- | --- | --- |
| 低对比度输入 | 119.5 | 20.9 | 96~159 |
| 均衡化后 | 132.4 | 70.1 | 0~255 |

标准差涨了 3.4 倍，原本挤在 64 个灰度级的图像被拉伸到满量程。

### 一个副作用要说明

均衡化后的直方图会出现梳状空隙（图中能看到）。因为映射是单调但不连续的整数映射，
多个输入灰度会被映射到同一个输出，中间就留下空档。这是数字图像均衡化的固有现象，不是 bug。

### 产出

`output/h3_04_hist_gray.png` —— 原图/结果 + 前后直方图 + LUT 曲线 + CDF
`output/h3_04_hist_color.png` —— 对 V 通道 vs 对 BGR 分别均衡（偏色对比）
`output/h3_04_hist_lowcontrast.png` —— 低对比度图像增强前后

## 注意

 图里的标注用英文：干净安装的 Ubuntu 没有中文字体，中文会变方框。
 `cv2` 的通道顺序是 BGR，用 matplotlib 显示前需要 `img[..., ::-1]`。
 每道题都保留一个"自检"环节（与 OpenCV 对照，或用数学性质验证），确保实现正确。
