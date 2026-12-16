# hw3 边缘检测与角点检测

姓名：戴明潇　　分支：hw3-python-戴明潇

## 运行环境

Python 3 + numpy + opencv-python + matplotlib，无其他依赖。
所有脚本直接 `python3 taskN.py` 运行，读取同目录下的 `input.jpg`，结果图输出到同目录。

## 文件结构

| 文件 | 内容 | 输出图 |
|------|------|--------|
| `input.jpg` | 输入图（原图缩放一半，JPG） | — |
| `task1.py` | 梯度算子：手写滑窗 Sobel，输出梯度幅值与方向 | `vis.png`（幅值）、`drc.png`（方向） |
| `task2.py` | Canny 边缘检测：task1 的梯度 + 非极大值抑制 + 双阈值滞回连接 | `nms.png`、`edges.png`、`task2_figure.png`（四步对比） |
| `task3.py` | Harris 角点检测：Ix²/IxIy/Iy² 乘积图高斯加权 + R 响应 + 相对阈值 + NMS | `corners.png`（红点叠加原图） |
| `task4.py` | 直方图均衡化：bincount 统计 + CDF 映射 + LUT 查表 | `balanced.png`、`task4_figure.png`（前后直方图对比） |

## AI 使用声明

代码（task1~task4.py）为本人手写；本 README 的措辞整理借助了 AI 辅助；另有一份 AI 生成的课程学习笔记仅供个人学习使用，不随本仓库提交。

## 关键参数及取值理由

- **task2 双阈值**：对 NMS 后非零幅值取 P75 分位数作低阈值，high = 2.5×low。
  取 P75 而非 P25 是因为本图幅值分布双峰：P25≈4 落在 JPEG 噪点区，会把噪声连进边缘
  （实测边缘占比 16.9%）；P75≈62 落在真实边缘区，结果占比 5.6%，与 cv2.Canny 的 6.8% 同量级。
- **task3**：α = 0.05（Harris 原文经验范围 0.04~0.06 内取中）；
  角点阈值用相对值 0.01×R.max()——R 的量级随图像对比度变化，固定阈值不通用。
- **高斯窗口**：task3 乘积图平滑用 5×5、σ=1，半径过小角点响应会碎。

## 验证（与 OpenCV 对拍）

- task1：手写滑窗 vs `cv2.Sobel`，幅值最大差 **0**（全程整数运算，无舍入差异）。
- task4：手写 LUT vs `cv2.equalizeHist`，逐像素最大差 **0**。
- task2：边缘像素占比 5.6%（cv2.Canny 同参数 6.8%），`task2_figure.png` 中轮廓位置重合。
- task3：932 个离散角点，屋檐转折、栏杆望柱处有点，天空与墙面无误报；
  与 `cv2.cornerHarris`（blockSize=5, k=0.05）过阈值区域同量级。

## 已知局限

- 直方图均衡化为全局操作，天空噪点会被同步增强（算法固有缺点）；
- Canny 未做高斯预平滑的独立步骤，直接复用 Sobel 自带的 [1,2,1] 平滑；
- 与 cv2 的对拍为轮廓级一致，不要求逐像素相同（核约定与阈值策略不同）。