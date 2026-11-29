# 输入图片均为input.jpg
## 作业一
*代码：sobel.py  |  产出：sobel_result.jpg*
 代码结构：
           定义函数
                    定义 X、Y 方向的 Sobel 核
                    卷积计算两个方向的梯度
                    合成梯度幅值
            if __name__ == "__main__":
                    读取图片，绘图（参考的是仓库里ipynb示范的写法）

## 作业二

*代码：canny.py  |  产出：canny_steps.jpg*
 代码结构：
           定义函数（传入图像，sigma，双阈值）
                    高斯滤波降噪（使用库函数）
                    计算梯度幅值与梯度方向
                    沿梯度方向进行非极大值抑制NMS
                    双阈值检测和边缘连接
            if __name__ == "__main__":
                    读取图片，绘图（参考的是仓库里ipynb示范的写法）

## 作业三

*代码：harris.py | 产出：harris_steps.png、harris_result.png、harris_windows.png*
    代码结构：
             定义函数 manual_harris_corner_detection（传入图像、k、阈值比例、NMS窗口半径）
                      高斯滤波降噪（使用库函数）
                      使用 Sobel 算子计算梯度 Ix、Iy
                      计算梯度平方与乘积 Ixx、Ixy、Iyy
                      对梯度乘积进行高斯加权，得到 Sxx、Sxy、Syy
                      计算各位置结构张量的行列式、迹，得到 Harris 响应值
                      按最大响应值的一定比例进行阈值筛选
                      在局部窗口内进行非极大值抑制，记录角点坐标
              定义函数 draw_corners（传入图像和角点坐标）
                       将灰度图转换为 BGR 图像，在角点位置绘制红色实心圆
               if __name__ == "__main__":
                       读取完整图片，调用函数完成 Harris 角点检测
                        绘制各阶段结果并保存（参考仓库中 ipynb 的示范写法）
                        对比 window_size 为 1、3、5 时的检测结果，
                        分别对应 3×3、7×7、11×11 的 NMS 窗口，展示窗口变化对角点数量和分布的影响

    
## 作业四

*代码：histogram.py | 产出：equalized.jpg, histogram_comparison.jpg*
代码结构：
        定义函数 calculate_histogram（传入灰度图像）
                创建长度为 256 的数组
                遍历像素，统计各灰度值出现的次数，返回直方图数据
        定义函数 manual_histogram_equalization（传入灰度图像）
                调用 calculate_histogram，统计原图直方图
                累加各灰度值的像素数量，计算累计概率 CDF
                将累计概率映射到 0～255 并四舍五入，生成灰度映射表
                根据映射表替换原图各像素的灰度值
                返回均衡化图像及原图直方图数据
        if __name__ == "__main__":
                读取图片，调用函数完成直方图均衡化
                绘制并保存均衡化前后的图像与直方图对比结果

## 以上 感谢
