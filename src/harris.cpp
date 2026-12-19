#include "harris.h"
#include "sobel.h"

using namespace cv;
using namespace std;

void myHarris(const Mat& gray,
              Mat& response,
              vector<Point>& corners,
              int windowSize,
              float k,
              float thresholdRatio)
{
    // 清空上一次检测的角点
    corners.clear();

    // ==========================
    // 第一步：高斯滤波
    // ==========================
    Mat blurred;
    GaussianBlur(gray, blurred, Size(3, 3), 0.8);

    // ==========================
    // 第二步：计算图像梯度
    // ==========================
    Mat gx, gy, magnitude;
    mySobel(blurred, gx, gy, magnitude);

    // ==========================
    // 第三步：计算梯度乘积
    // ==========================
    Mat Ixx = gx.mul(gx);
    Mat Iyy = gy.mul(gy);
    Mat Ixy = gx.mul(gy);

    // ==========================
    // 第四步：高斯加权
    // ==========================
    Mat Sxx, Syy, Sxy;

    Size window(windowSize, windowSize);

    GaussianBlur(Ixx, Sxx, window, 0);
    GaussianBlur(Iyy, Syy, window, 0);
    GaussianBlur(Ixy, Sxy, window, 0);

    // ==========================
    // 第五、六步：计算 Harris 响应
    // ==========================
    response = Mat::zeros(gray.size(), CV_32F);

    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            float a = Sxx.at<float>(y, x);
            float b = Sxy.at<float>(y, x);
            float c = Syy.at<float>(y, x);

            // 二阶矩矩阵 M 的行列式
            float det = a * c - b * b;

            // 二阶矩矩阵 M 的迹
            float trace = a + c;

            // Harris 响应函数
            response.at<float>(y, x) =
                det - k * trace * trace;
        }
    }

    // ==========================
    // 第七步：设置响应阈值
    // ==========================
    double maxResponse;
    minMaxLoc(response, nullptr, &maxResponse);

    if (maxResponse <= 0)
        return;

    float threshold = thresholdRatio * maxResponse;

    // ==========================
    // 第八步：阈值筛选与 NMS
    // ==========================
    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            float current = response.at<float>(y, x);

            // 响应值不足，不作为候选角点
            if (current <= threshold)
                continue;

            bool isMaximum = true;

            // 在 3×3 邻域内寻找局部最大值
            for (int i = -1; i <= 1; i++)
            {
                for (int j = -1; j <= 1; j++)
                {
                    if (i == 0 && j == 0)
                        continue;

                    if (response.at<float>(y + i, x + j)
                        >= current)
                    {
                        isMaximum = false;
                        break;
                    }
                }

                if (!isMaximum)
                    break;
            }

            // 保存检测到的角点坐标
            if (isMaximum)
            {
                corners.push_back(Point(x, y));
            }
        }
    }
}