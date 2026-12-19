#pragma once

#include <opencv2/opencv.hpp>

// 手动计算 Sobel 梯度
void mySobel(const cv::Mat& gray,
             cv::Mat& gx,
             cv::Mat& gy,
             cv::Mat& magnitude);