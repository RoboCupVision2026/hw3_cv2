#include "histogram.h"
#include <algorithm>
#include <cmath>

using namespace cv;
using namespace std;

// 手动实现直方图均衡化
void myHistogramEqualization(const Mat& gray,
                             Mat& result)
{
    // ==========================
    // 第一步：统计灰度直方图
    // ==========================
    int histogram[256] = {0};

    int totalPixels = gray.rows * gray.cols;

    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            uchar pixel = gray.at<uchar>(y, x);
            histogram[pixel]++;
        }
    }

    // ==========================
    // 第二步：计算累积分布函数
    // ==========================
    float cdf[256] = {0};

    float cumulative = 0;

    for (int i = 0; i < 256; i++)
    {
        cumulative +=
            static_cast<float>(histogram[i]) / totalPixels;

        cdf[i] = cumulative;
    }

    // 寻找第一个非零累计概率
    float cdfMin = 0;

    for (int i = 0; i < 256; i++)
    {
        if (histogram[i] > 0)
        {
            cdfMin = cdf[i];
            break;
        }
    }

    // 如果整张图像只有一种灰度，则保持原图
    if (cdfMin >= 1.0f)
    {
        result = gray.clone();
        return;
    }

    // ==========================
    // 第三步：建立灰度映射表
    // ==========================
    uchar mapping[256] = {0};

    for (int i = 0; i < 256; i++)
    {
        float value =
            (cdf[i] - cdfMin) / (1.0f - cdfMin) * 255;

        mapping[i] = static_cast<uchar>(
            std::round(std::clamp(value, 0.0f, 255.0f)));
    }

    // ==========================
    // 第四步：应用灰度映射
    // ==========================
    result = Mat::zeros(gray.size(), CV_8U);

    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            uchar pixel = gray.at<uchar>(y, x);

            result.at<uchar>(y, x) = mapping[pixel];
        }
    }
}


// 绘制灰度直方图
Mat drawHistogram(const Mat& gray)
{
    int histogram[256] = {0};

    // 统计每个灰度等级的像素数量
    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            histogram[gray.at<uchar>(y, x)]++;
        }
    }

    // 找到最大频数
    int maxCount = 0;

    for (int i = 0; i < 256; i++)
    {
        maxCount = max(maxCount, histogram[i]);
    }

    // 创建白色画布
    int width = 512;
    int height = 300;

    Mat canvas(height, width, CV_8UC3,
               Scalar(255, 255, 255));

    if (maxCount == 0)
        return canvas;

    // 绘制256个灰度等级对应的柱状图
    for (int i = 0; i < 256; i++)
    {
        int barHeight = static_cast<int>(
            static_cast<float>(histogram[i]) /
            maxCount * (height - 1));

        if (barHeight == 0)
            continue;

        rectangle(canvas,
                  Point(i * 2, height - barHeight),
                  Point(i * 2 + 1, height - 1),
                  Scalar(60, 60, 60),
                  FILLED);
    }

    return canvas;
}