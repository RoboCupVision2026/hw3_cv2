#include <opencv2/opencv.hpp>
#include <iostream>
#include "sobel.h"
#include "canny.h"
#include "harris.h"
#include "histogram.h"

using namespace std;
using namespace cv;

int main()
{
    // 读取图像
    Mat image = imread("images/temple_day.png");

    if (image.empty())
    {
        cerr << "Failed to load image!" << endl;
        return -1;
    }

    // 转换为灰度图
    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);

    // 调用手写 Sobel 算法
    Mat gx, gy, magnitude;
    mySobel(gray, gx, gy, magnitude);

    // 将梯度结果转换为可视化图像
    Mat showX, showY, showMagnitude;

    normalize(abs(gx), showX, 0, 255, NORM_MINMAX, CV_8U);
    normalize(abs(gy), showY, 0, 255, NORM_MINMAX, CV_8U);
    normalize(magnitude, showMagnitude, 0, 255,
              NORM_MINMAX, CV_8U);

    // 显示图像
    imshow("Original", image);
    imshow("Sobel X", showX);
    imshow("Sobel Y", showY);
    imshow("Sobel Magnitude", showMagnitude);

    // 保存实验结果
    imwrite("results/sobel_x.png", showX);
    imwrite("results/sobel_y.png", showY);
    imwrite("results/sobel_magnitude.png", showMagnitude);

    // ==========================
// Canny 边缘检测实验
// ==========================

// 读取夜间天坛图片
Mat cannyImage = imread("images/temple_night.png");

if (cannyImage.empty())
{
    cerr << "Failed to load Canny image!" << endl;
    return -1;
}

// 转换为灰度图
Mat cannyGray;
cvtColor(cannyImage, cannyGray, COLOR_BGR2GRAY);

// 调用手写 Canny 算法
Mat cannyMagnitude, cannyNms, cannyEdges;

myCanny(cannyGray,
        cannyMagnitude,
        cannyNms,
        cannyEdges,
        50, 150);

// 将浮点结果转换为可视化图像
Mat showCannyGradient, showCannyNms;

normalize(cannyMagnitude, showCannyGradient,
          0, 255, NORM_MINMAX, CV_8U);

normalize(cannyNms, showCannyNms,
          0, 255, NORM_MINMAX, CV_8U);

// 显示实验结果
imshow("Canny Original", cannyImage);
imshow("Canny Gradient", showCannyGradient);
imshow("Canny NMS", showCannyNms);
imshow("Canny Edges", cannyEdges);

// 保存实验结果
imwrite("results/canny_gradient.png", showCannyGradient);
imwrite("results/canny_nms.png", showCannyNms);
imwrite("results/canny_edges.png", cannyEdges);
    
// ==========================
// Harris 角点检测实验
// ==========================

// 读取棋盘图片
Mat harrisImage = imread("images/chessboard.png");

if (harrisImage.empty())
{
    cerr << "Failed to load Harris image!" << endl;
    return -1;
}

// 转换为灰度图
Mat harrisGray;
cvtColor(harrisImage, harrisGray, COLOR_BGR2GRAY);

// 设置三种窗口大小
int windowSizes[] = {3, 5, 9};

// 分别进行角点检测
for (int windowSize : windowSizes)
{
    Mat response;
    vector<Point> corners;

    // 调用手写 Harris 算法
    myHarris(harrisGray,
             response,
             corners,
             windowSize,
             0.04f,
             0.01f);

    // 复制原图，避免修改原始图像
    Mat harrisResult = harrisImage.clone();

    // 使用红色实心圆标记角点
    for (const Point& p : corners)
    {
        circle(harrisResult,
               p,
               3,
               Scalar(0, 0, 255),
               -1);
    }

    // 根据窗口大小设置名称
    string name = "Harris " + to_string(windowSize);

    // 显示检测结果
    imshow(name, harrisResult);

    // 保存实验结果
    imwrite("results/harris_" +
            to_string(windowSize) +
            ".png", harrisResult);

    // 输出检测到的角点数量
    cout << "Window size: " << windowSize
         << ", Corners: " << corners.size()
         << endl;
}

// ==========================
// 直方图均衡化实验
// ==========================

// 读取绣球花图片
Mat histogramImage = imread("images/hydrangea.png");

if (histogramImage.empty())
{
    cerr << "Failed to load histogram image!" << endl;
    return -1;
}

// 转换为灰度图
Mat histogramGray;

cvtColor(histogramImage,
         histogramGray,
         COLOR_BGR2GRAY);

// 调用手写直方图均衡化算法
Mat equalized;

myHistogramEqualization(histogramGray, equalized);

// 绘制处理前后的直方图
Mat histBefore = drawHistogram(histogramGray);
Mat histAfter = drawHistogram(equalized);

// 显示处理前后的图像
imshow("Histogram Original", histogramGray);
imshow("Histogram Equalized", equalized);

// 显示处理前后的直方图
imshow("Histogram Before", histBefore);
imshow("Histogram After", histAfter);

// 保存实验结果
imwrite("results/histogram_original.png", histogramGray);
imwrite("results/histogram_equalized.png", equalized);
imwrite("results/histogram_before.png", histBefore);
imwrite("results/histogram_after.png", histAfter);

    waitKey(0);
    destroyAllWindows();

    return 0;
}