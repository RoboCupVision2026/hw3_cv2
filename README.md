# 计算机视觉作业 3：边缘与角点检测

西安交通大学 RoboCup 视觉组培训作业。作业包含四道题：

1. 手写 Sobel 梯度算子，并可视化滤波结果；
2. 手写 Canny 边缘检测；
3. 手写 Harris 角点检测；
4. 手写直方图均衡化。

四道题默认使用同一张输入图 `data/xjtu_gate.png`（474×266，校门图的灰度版本）。
核心算法全部手写；OpenCV 只用于读图、和手写结果做对照，以及画角点圆圈。

## 结果预览

### 任务 1：Sobel 梯度算子

![任务 1 结果](results/task1_sobel.png)

图中依次展示原图、手写 Gx、手写 Gy、手写幅值、`cv2.Sobel` 对照和梯度方向。
Gx 是 x 方向导数，突出**竖直边缘**；Gy 是 y 方向导数，突出**水平边缘**。

### 任务 2：Canny 边缘检测

![任务 2 结果](results/task2_canny.png)

展示高斯滤波、梯度幅值、非极大抑制、双阈值、滞后连接后的最终边缘，
以及同一张高斯平滑图、同一组阈值下的 `cv2.Canny` 对照。

### 任务 3：Harris 角点检测

![任务 3 结果](results/task3_harris.png)

展示 Harris 响应图、手写检测结果和 `cv2.cornerHarris` 对照。
`cv2.cornerHarris` 默认使用 box 窗口，与手写的高斯窗口不是同一种加权方式，
因此两者的角点数量不会完全相同。

### 任务 4：直方图均衡化

![任务 4 结果](results/task4_histeq.png)

展示原图、手写均衡结果、`cv2.equalizeHist` 对照、前后直方图和 CDF 映射曲线。

## 目录结构

```text
homework3/
├── README.md                 本文件
├── requirements.txt          Python 依赖
├── make_test_images.py       生成 data/ 下的测试图
├── data/
│   ├── xjtu_gate.png         四道题默认输入图
│   ├── test_image.png        棋盘格/圆/矩形测试图
│   └── low_contrast.png      低对比度测试图（用于验证 cdf_min 口径）
├── results/
│   ├── task1_sobel.png
│   ├── task2_canny.png
│   ├── task3_harris.png
│   └── task4_histeq.png
└── src/
    ├── common.py             手写卷积、高斯核、Sobel、显示归一化
    ├── task1_sobel.py        第 1 题
    ├── task2_canny.py        第 2 题
    ├── task3_harris.py       第 3 题
    ├── task4_histeq.py       第 4 题
    └── verify.py             边界条件和对照结果的自检脚本
```

## 运行方法

建议使用 Python 3.10+，在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python src/task1_sobel.py
python src/task2_canny.py
python src/task3_harris.py
python src/task4_histeq.py
python src/verify.py
```

脚本默认读取 `data/xjtu_gate.png`，结果写入 `results/`。也可以指定图片：

```bash
python src/task1_sobel.py --image data/xjtu_gate.png
python src/task2_canny.py --image data/xjtu_gate.png --sigma 1.0
python src/task3_harris.py --image data/xjtu_gate.png --k 0.05
python src/task4_histeq.py --image data/low_contrast.png --match-opencv
```

开发时使用 Python 3.15.2、numpy 2.5.5、opencv-python 5.1.0、matplotlib 3.11.2 验证；
代码只使用 `numpy`、`opencv-python`、`matplotlib` 三个依赖。

## 实现说明

### 公共部分：`src/common.py`

* `convolve2d(image, kernel, border="reflect")`
  先补边，再逐像素做二维卷积。默认 `reflect` 对应 OpenCV 的
  `BORDER_REFLECT_101`，因此 Sobel 可以在边界处也和 `cv2.Sobel` 逐像素对齐。
* `gaussian_kernel(size, sigma)`
  按二维高斯公式生成核，并除以总和归一化。
* `sobel_gradient(gray)`
  使用标准 Sobel 核：

  ```text
  Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
  Ky = [[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]]
  ```

  然后计算 `Gx`、`Gy`、`sqrt(Gx²+Gy²)` 和
  `atan2(Gy, Gx) mod 180°`。方向取模 180°，因为无向边缘的两个方向等价。
* `to_uint8` / `signed_to_uint8`
  分别用于非负幅值图和带正负号的 Gx/Gy 图显示。Gx/Gy 以 0 为中心显示，
  0 对应中灰，便于观察符号。

### 任务 1：`src/task1_sobel.py`

* 手写 Sobel：`gx, gy, magnitude, angle = sobel_gradient(gray)`。
* 对照：`cv2.Sobel` 同样使用 `BORDER_REFLECT_101`，并分别计算 Gx、Gy 和幅值。
* 输出 6 个面板：原图、Gx、Gy、幅值、OpenCV 幅值、梯度方向。
* 方向图使用 HSV 循环色表，并附色条；0° 与 180° 在色表上首尾相接。
* 边界条件一致后，手写 Sobel 与 `cv2.Sobel` 的最大绝对误差为 **0**。

这里特别区分了两个容易写反的标注：

* `Gx = ∂I/∂x`：x 方向梯度，响应**竖直边缘**；
* `Gy = ∂I/∂y`：y 方向梯度，响应**水平边缘**。

### 任务 2：`src/task2_canny.py`

完整流程：

1. 用 5×5 高斯核（默认 σ=1.0）平滑；
2. Sobel 求梯度幅值和方向；
3. 沿梯度方向做 3×3 非极大抑制；
4. 双阈值分类：强边缘 255、弱边缘 75、非边缘 0；
5. 滞后阈值连接：弱边缘与强边缘 8 邻域连通才保留。

默认阈值为：

```text
high = 0.2 × max(magnitude)      ≈ 91.22
low  = 0.4 × high                ≈ 36.49
```

**NMS 方向约定**：图像坐标中 y 轴向下，因此

```text
angle = atan2(Gy, Gx) mod 180°
```

* 0° 比较左右；
* 45° 比较右下 `(i+1,j+1)` 与左上 `(i-1,j-1)`；
* 90° 比较上下；
* 135° 比较右上 `(i-1,j+1)` 与左下 `(i+1,j-1)`。

45° 和 135° 的邻域非常容易写反；一旦写反，会沿边缘方向做抑制，
造成边缘断裂或双像素。`src/verify.py` 用构造的小矩阵专门检查了四个方向分支。

滞后连接使用补边后的强边缘图，避免 `i=0` 或 `j=0` 的切片负索引回绕；
常量图没有梯度时直接返回全 0，避免 `high=0` 把整幅图误判为强边缘。

`cv2.Canny` 对照使用**同一张高斯平滑图、同一组阈值**，并设置
`L2gradient=True`，避免把“预处理不同”误当成算法差异。
手写结果 16234 个边缘像素，`cv2.Canny` 16339 个，数量相对差约 0.64%。
两者不要求逐像素相同，因为 OpenCV 的 NMS 细节和内部高斯处理与教学版实现不同。

### 任务 3：`src/task3_harris.py`

结构张量和响应：

```text
A = G * (Ix²)
B = G * (Ix·Iy)
C = G * (Iy²)
R = det(M) - k·trace(M)²
  = (A·C - B²) - k·(A + C)²
```

* `Ix`、`Iy` 由手写 Sobel 得到；
* `G` 是默认 5×5、σ=1.0 的高斯窗口；
* 默认 `k=0.05`；
* 阈值：`threshold = 0.1 × max(R)`；
* 在正响应上做 5×5 非极大抑制，返回 `(x, y)` 角点坐标；
* 邻域内出现相同最大值时，只保留扫描顺序中的第一个，避免高原重复。

对照使用 `cv2.cornerHarris`，并对其响应使用同一套阈值和 5×5 非极大抑制。
`cv2.cornerHarris` 的 `blockSize` 是 box 窗口，手写版本是高斯窗口，
因此两者角点数量和具体位置会有少量差异：本图手动检测 181 个，
OpenCV 对照 164 个。

### 任务 4：`src/task4_histeq.py`

严格按课件中的离散公式实现：

```text
p(r_k) = n_k / N
CDF(r_k) = Σ p(r_i)
s_k = round(255 · CDF(r_k))
输出图像 = LUT[输入图像]
```

* 用 `np.bincount` 统计直方图；
* 用 `np.cumsum` 求 CDF；
* 用 `floor(x + 0.5)` 实现四舍五入（half-up）；
* 用查找表一次性替换整幅图，复杂度 O(N)。

**关于 OpenCV 的 `cdf_min` 差异**：OpenCV 的 `equalizeHist` 会减去第一个
非零灰度对应的 CDF，再做全范围拉伸；本实现默认严格使用课件的公式，
不减去 `cdf_min`。在 `xjtu_gate.png` 上两者恰好一致（最大差异 0）；
在 `data/low_contrast.png` 上，课件公式与 OpenCV 会相差最多 8 个灰度级。
如果希望完全对齐 OpenCV 的映射，使用：

```bash
python src/task4_histeq.py --match-opencv
```

此时最大差异为 0。这不是浮点误差，而是两种离散映射口径的差别，
图中也对此做了标注。

## 参数一览

| 题目 | 主要参数 | 默认值 |
| --- | --- | --- |
| 任务 1 | 无（Sobel 3×3） | — |
| 任务 2 | 高斯尺寸 / σ / high ratio / low ratio | 5 / 1.0 / 0.2 / 0.4 |
| 任务 3 | k / 高斯窗口 / σ / 阈值比例 | 0.05 / 5 / 1.0 / 0.1 |
| 任务 4 | cdf_min 口径 | 课件公式（不减） |

## 自检结果

`python src/verify.py` 会检查算法性质、边界情况和结果文件，当前输出：

```text
[PASS] 高斯核已归一化
[PASS] 高斯核关于中心对称
[PASS] 手写 Sobel 与 cv2.Sobel 在 BORDER_REFLECT_101 下逐像素一致
[PASS] 梯度方向落在 [0, 180)
[PASS] 竖直边缘只触发 Gx（x 方向梯度）
[PASS] 水平边缘只触发 Gy（y 方向梯度）
[PASS] NMS 的 0° 分支比较左右邻居
[PASS] NMS 的 45° 分支比较右下—左上邻居
[PASS] NMS 的 90° 分支比较上下邻居
[PASS] NMS 的 135° 分支比较右上—左下邻居
[PASS] NMS 保留没有更强邻居的局部极大值
[PASS] 滞后阈值不会跨图像边界错误连接
[PASS] 与强边缘 8 邻域连通的弱边缘被保留，孤立弱边缘被删除
[PASS] Canny 各阶段与输入尺寸一致
[PASS] Canny 最终结果是二值图（0/255）
[PASS] Canny 自适应阈值满足 high > low > 0
[PASS] xjtu_gate.png 上检测到足够多的边缘像素
[PASS] 常量图的 Canny 输出全 0，不存在退化误检
[INFO] 手动边缘像素=16234, cv2=16339, 相对差=0.643%
[PASS] 手写 Canny 与 OpenCV 对照的边缘数量在 10% 内
[PASS] 平坦区域的 Harris 响应为 0
[PASS] 平坦区域不产生角点
[PASS] 直线边缘的 Harris 响应不为正
[PASS] 方块角点产生正 Harris 响应
[PASS] 方块至少检测到 4 个角点
[PASS] 角点阈值随最大响应自适应
[PASS] 直方图计数之和等于像素总数
[PASS] CDF 维度为 256 且最终值为 1
[PASS] 均衡化查找表单调不减
[PASS] 均衡化输出尺寸和类型正确
[PASS] xjtu_gate.png 上课件公式结果与 cv2.equalizeHist 一致
[PASS] 低对比度测试图存在
[PASS] 减 cdf_min 口径在低对比度图上与 OpenCV 一致
[PASS] 结果图已生成：task1_sobel.png
[PASS] 结果图已生成：task2_canny.png
[PASS] 结果图已生成：task3_harris.png
[PASS] 结果图已生成：task4_histeq.png

全部自检通过。
```

## 提交说明

提交到 Gitee 时，请保留 `src/`、`data/`、`results/`、`README.md` 和
`requirements.txt`，不要把 `__pycache__/` 一起提交。若修改了算法参数，
重新运行四个任务脚本和 `src/verify.py`，确认结果图与自检都通过后再推送。
