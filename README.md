# 视觉组第 3 次作业 说明文档

姓名：戴明潇

## 提交的文件

- `task1.py`：梯度算子，手写滑窗 Sobel
- `task2.py`：手写 Canny 边缘检测
- `task3.py`：手写 Harris 角点检测
- `task4.py`：手写直方图均衡化
- `input.jpg`：测试图，一张钟楼夜景，原图缩到一半存的 JPG，大概 75 KB
- 结果图：`vis.png`、`drc.png`（task1 幅值图、方向图），`nms.png`、`edges.png`、`task2_figure.png`（task2），`corners.png`（task3），`balanced.png`、`task4_figure.png`（task4）

环境是 Python 3 + numpy + opencv-python + matplotlib，没有别的依赖。四个脚本直接 `python3 taskN.py` 就能跑，都读同目录的 `input.jpg`，结果图也输出到同目录。task2 和 task4 最后会弹 matplotlib 窗口，`task2_figure.png`、`task4_figure.png` 就是窗口里存的。

## 代码结构

四道题的核心算法都是自己写的，`filter2D`、`GaussianBlur`、`Canny`、`cornerHarris`、`equalizeHist` 都没用。cv2 只用来 imread/imwrite，另外 task2 里有一行 `cv2.Canny` 只是为了出一张对比图。

### task1 梯度算子

Sobel 的两个 3×3 核写死在开头，滑窗就是拿核在灰度图上逐像素扫（3×3 窗口逐元素相乘再求和），输出两份：幅值 value 和方向 direction，方向用的是 `arctan2`。滑窗不补边，所以输出比原图小一圈，588×785。

存图前做了两件事：幅值按最大值归一化到 0~255 存 `vis.png`；方向用 `(direction+π)/(2π)*255` 映射到 0~255 存 `drc.png`。和 `cv2.Sobel` 对拍过，最大差 0。

### task2 Canny

第一步的梯度和 task1 一样。NMS 把方向按 π/4 分成 4 个桶（0 水平、1 是 45°、2 垂直、3 是 135°），每个像素和自己梯度方向上的两个邻居比，不是局部最大就置 0，结果存 `nms.png`。

双阈值的 low 取 NMS 后非零幅值的 75 分位（大概 62），high = 2.5×low（大概 155）。当时先试的 25 分位，low 只有 4，正好落在 JPEG 噪点那一堆里，出来满图碎边缘，边缘像素占了 16.9%；换成 75 分位之后是 5.6%，和 `cv2.Canny(60,150)` 的 6.8% 差不多。

滞回连接是弱边缘（low 到 high 之间）只要 3×3 邻域里有强边缘就升级，外面套了 while 循环反复扫，直到某一轮没有新升级为止，不然单遍扫描只能顺着一个方向连。最后强边缘存 `edges.png`。`task2_figure.png` 是四张图拼一起：梯度、NMS、最终边缘、cv2.Canny 对比。

### task3 Harris

Sobel 求 Ix、Iy，然后算 Ix²、IxIy、Iy² 三张乘积图，各自高斯加权：5×5 高斯核（sigma=1）用的 `Gaussion` 和 `mk_mgrid` 是 cv1 作业 task2、task3 写过的，加权滑窗 `filtering_reflect` 是 cv1 作业 task4 的 reflect 填充版，直接搬过来，只把原来写死的 P、Q 换成 img.shape，去掉了 `astype(np.uint8)` 保留浮点（乘积图数值到百万级，转 uint8 会溢出）。然后套 `R = det(M) - α·trace(M)²`，α 取 0.05。

角点是 R 大于 0.01×R.max() 并且是 3×3 邻域最大值的位置，一共找到 932 个。红点是布尔掩码直接刷到彩色图上（BGR 的 (0,0,255)），`corners.png` 是原图叠红点。刷之前裁掉了一圈边，因为滑窗输出比原图小一圈，is_corner 的 (p,q) 对应原图的 (p+1,q+1)。

### task4 直方图均衡化

`np.bincount` 统计 256 个灰度的个数，`np.cumsum` 算 CDF，乘 255 四舍五入得到 256 格的查找表，然后双重循环查表替换。和 `cv2.equalizeHist` 对拍最大差 0。`balanced.png` 是均衡后的图，`task4_figure.png` 是前后直方图并排。均衡前后像素标准差从 48.3 变成 72.5，分布明显铺开了。

## 测试结果

下面都是在本仓库这张 `input.jpg`（787×590）上测的。

- task1：手写滑窗和 `cv2.Sobel(CV_64F, ksize=3)` 对拍，幅值最大差 0
- task2：边缘像素 5.6%，`cv2.Canny(gray, 62, 155)` 是 6.8%，轮廓位置基本重合；edge 图里屋檐、栏杆、柱子的线是连着的，天空干净
- task3：932 个角点，占 0.2%；上半张天空只有 29 个点（基本在塔尖附近），红点落在檐角、栏杆望柱头、柱顶这些地方
- task4：和 `cv2.equalizeHist` 对拍最大差 0，对比度提升，暗部细节能看出来了

## 对照作业要求

- 第 1 题 梯度算子：手写 Sobel 滤波，幅值图和方向图都输出了，看 `vis.png`、`drc.png`
- 第 2 题 Canny：手写 NMS + 双阈值，中间步骤和 cv2 对比拼在 `task2_figure.png`
- 第 3 题 Harris：手写响应和阈值筛选，角点叠在原图上，看 `corners.png`
- 第 4 题 直方图均衡化：手写 CDF 映射，结果图 `balanced.png`，直方图对比 `task4_figure.png`

## 没做好的地方

- task2 的 NMS 方向桶用截断取整，刚好卡在 22.5°、67.5° 这些边界上的像素归到哪个桶有半个桶的误差，影响不大但不算严格。
- 双阈值是按这张图的分位数定的（P75），换一张亮暗差别大的图要重新看一眼 low/high 的值。
- 和 cv2 的对拍只是轮廓级一致，不要求逐像素相同，cv2 内部的平滑和阈值策略跟手写的不一样，边缘比 cv2 少了大概 1.2 个百分点的像素。
- 直方图均衡化是全局的，这张图天空的噪点也被一起增强了，原图暗部其实比较干净。
