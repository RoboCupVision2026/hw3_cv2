#pragma once

#include <opencv2/opencv.hpp>

// 手动实现 Harris 角点检测
void myHarris(const cv::Mat& gray,
              cv::Mat& response,
              std::vector<cv::Point>& corners,
              int windowSize,
              float k,
              float thresholdRatio);