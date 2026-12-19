#include "sobel.h"
#include <cmath>

using namespace cv;

void mySobel(const Mat& gray,
             Mat& gx,
             Mat& gy,
             Mat& magnitude)
{
    // 定义 X 方向 Sobel 卷积核
    int kernelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    // 定义 Y 方向 Sobel 卷积核
    int kernelY[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    // 创建与原图尺寸相同的浮点型矩阵
    gx = Mat::zeros(gray.size(), CV_32F);
    gy = Mat::zeros(gray.size(), CV_32F);
    magnitude = Mat::zeros(gray.size(), CV_32F);

    // 遍历图像内部像素，暂不处理最外层边界
    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            float sumX = 0;
            float sumY = 0;

            // 遍历当前像素周围的 3×3 区域
            for (int i = -1; i <= 1; i++)
            {
                for (int j = -1; j <= 1; j++)
                {
                    float pixel =
                        gray.at<uchar>(y + i, x + j);

                    sumX += pixel * kernelX[i + 1][j + 1];
                    sumY += pixel * kernelY[i + 1][j + 1];
                }
            }

            // 保存两个方向的梯度
            gx.at<float>(y, x) = sumX;
            gy.at<float>(y, x) = sumY;

            // 计算梯度幅值
            magnitude.at<float>(y, x) =
                std::sqrt(sumX * sumX + sumY * sumY);
        }
    }
}