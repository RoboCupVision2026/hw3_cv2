#pragma once

#include <opencv2/opencv.hpp>

// 手动实现 Canny 边缘检测
void myCanny(const cv::Mat& gray,
             cv::Mat& magnitude,
             cv::Mat& nms,
             cv::Mat& edges,
             float lowThreshold,
             float highThreshold);