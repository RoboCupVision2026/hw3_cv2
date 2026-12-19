#pragma once

#include <opencv2/opencv.hpp>

// 手动实现直方图均衡化
void myHistogramEqualization(const cv::Mat& gray,
                             cv::Mat& result);

// 绘制灰度直方图
cv::Mat drawHistogram(const cv::Mat& gray);