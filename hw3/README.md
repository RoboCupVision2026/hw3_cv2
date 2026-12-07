# HW3 边缘与角点检测

## 文件

- `task1.ipynb`：Sobel 梯度算子，展示 |Gx|、|Gy| 和梯度幅值
- `task2.ipynb`：手动实现 Canny，按步骤展示高斯滤波、梯度、NMS、双阈值与边缘连接
- `task3.ipynb`：手动实现 Harris，展示梯度、Ix²/Iy²/IxIy、响应 R、角点，并比较窗口大小
- `task4.ipynb`：手动实现直方图均衡化
- `images/lena.jpg`：测试图
- `output/`：各步骤结果图

## 代码结构

每个 notebook 第一个 cell 放导入和辅助函数（高斯核、reflect padding、二维相关），后面的 cell 按实验步骤依次计算并画图：

- Canny：`gaussian_blur` → `sobel` → `non_max_suppression` → `hysteresis`
- Harris：`gaussian_blur` → `sobel` → `harris_response` → `corner_mask`
- 直方图均衡：`hist_equalize`

核心算法都用 numpy 手写，没有调用 cv2。

## 运行

需要 numpy、matplotlib、Pillow，用 Jupyter 打开对应 notebook 依次运行。
