#include "canny.h"
#include "sobel.h"
#include <cmath>
#include <queue>

using namespace cv;
using namespace std;

void myCanny(const Mat& gray,
             Mat& magnitude,
             Mat& nms,
             Mat& edges,
             float lowThreshold,
             float highThreshold)
{
    // ==========================
    // 第一步：高斯滤波
    // ==========================
    Mat blurred;
    GaussianBlur(gray, blurred, Size(5, 5), 1.4);

    // ==========================
    // 第二步：计算梯度
    // ==========================
    Mat gx, gy;
    mySobel(blurred, gx, gy, magnitude);

    // ==========================
    // 第三步：非极大值抑制
    // ==========================
    nms = Mat::zeros(gray.size(), CV_32F);

    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            float dx = gx.at<float>(y, x);
            float dy = gy.at<float>(y, x);

            // 计算梯度方向，并转换为角度
            float angle = atan2(dy, dx) * 180.0 / CV_PI;

            // 将角度统一到 0~180 度
            if (angle < 0)
                angle += 180;

            float current = magnitude.at<float>(y, x);
            float neighbor1 = 0;
            float neighbor2 = 0;

            // 0 度方向
            if (angle < 22.5 || angle >= 157.5)
            {
                neighbor1 = magnitude.at<float>(y, x - 1);
                neighbor2 = magnitude.at<float>(y, x + 1);
            }
            // 45 度方向
            else if (angle < 67.5)
            {
                neighbor1 = magnitude.at<float>(y - 1, x - 1);
                neighbor2 = magnitude.at<float>(y + 1, x + 1);
            }
            // 90 度方向
            else if (angle < 112.5)
            {
                neighbor1 = magnitude.at<float>(y - 1, x);
                neighbor2 = magnitude.at<float>(y + 1, x);
            }
            // 135 度方向
            else
            {
                neighbor1 = magnitude.at<float>(y - 1, x + 1);
                neighbor2 = magnitude.at<float>(y + 1, x - 1);
            }

            // 保留梯度方向上的局部最大值
            if (current >= neighbor1 && current >= neighbor2)
            {
                nms.at<float>(y, x) = current;
            }
        }
    }

    // ==========================
    // 第四步：双阈值检测
    // ==========================
    edges = Mat::zeros(gray.size(), CV_8U);

    const uchar STRONG = 255;
    const uchar WEAK = 128;

    queue<Point> q;

    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            float value = nms.at<float>(y, x);

            if (value >= highThreshold)
            {
                edges.at<uchar>(y, x) = STRONG;

                // 将强边缘加入队列
                q.push(Point(x, y));
            }
            else if (value >= lowThreshold)
            {
                edges.at<uchar>(y, x) = WEAK;
            }
        }
    }

    // ==========================
    // 第五步：BFS 边缘连接
    // ==========================
    while (!q.empty())
    {
        Point p = q.front();
        q.pop();

        // 搜索当前像素周围的八邻域
        for (int i = -1; i <= 1; i++)
        {
            for (int j = -1; j <= 1; j++)
            {
                if (i == 0 && j == 0)
                    continue;

                int ny = p.y + i;
                int nx = p.x + j;

                // 检查是否越界
                if (ny < 0 || ny >= gray.rows ||
                    nx < 0 || nx >= gray.cols)
                    continue;

                // 将相连的弱边缘转化为强边缘
                if (edges.at<uchar>(ny, nx) == WEAK)
                {
                    edges.at<uchar>(ny, nx) = STRONG;
                    q.push(Point(nx, ny));
                }
            }
        }
    }

    // 删除未能连接到强边缘的弱边缘
    for (int y = 0; y < gray.rows; y++)
    {
        for (int x = 0; x < gray.cols; x++)
        {
            if (edges.at<uchar>(y, x) != STRONG)
                edges.at<uchar>(y, x) = 0;
        }
    }
}
