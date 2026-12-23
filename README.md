# cv2

電腦視覺作業 3：梯度濾波、Canny、Harris 角點和直方圖均衡化。

## 執行

需要 `numpy`、`opencv-python` 和 `matplotlib`：

```bash
pip install numpy opencv-python matplotlib
python cv2.py
```

測試圖是 `test_image.png`。執行後會把各題結果存到 `cv2_pic/`，最後再合成一張 `cv2_pic.png`。

## 程式結構

主要程式都在 `cv2.py`：

| 函式 | 說明 |
| --- | --- |
| `convolve2d` | 手寫的二維卷積，會先做 reflect padding 再逐點乘加 |
| `gaussian_kernel` | 產生二維高斯核 |
| `sobel_xy` | 用 3×3 的 Sobel 核算水平和垂直梯度 |
| `non_max_suppression` | Canny 的非極大值抑制 |
| `edge_link` | Canny 的雙閾值與 8 連通邊緣連接 |
| `manual_canny` | 手動 Canny 的主流程 |
| `local_maximum` | 找 Harris 響應圖的局部最大值 |
| `task_sobel` | 第 1 題的結果圖 |
| `task_canny` | 第 2 題的結果圖 |
| `task_harris` | 第 3 題的角點偵測與結果圖 |
| `histogram_equalization` | 手算直方圖、CDF 和 LUT，做均衡化 |
| `task_histogram` | 第 4 題的結果圖 |
| `make_overview` | 把四張結果圖合併成 `cv2_pic.png` |

`cv2.py` 的檔名和 OpenCV 的模組同名，所以程式開頭先把目前資料夾從 `sys.path` 移掉，不然 `import cv2` 會讀到這個檔案自己。

OpenCV 用在讀圖、轉灰階、畫角點和顯示對照圖；Sobel、Canny、Harris 的計算和直方圖均衡化都是自己寫的。

## 結果圖

![Sobel 梯度濾波](cv2_pic/cv2_pic_sobel.png)

![Canny 邊緣檢測](cv2_pic/cv2_pic_canny.png)

![Harris 角點檢測](cv2_pic/cv2_pic_harris.png)

![直方圖均衡化](cv2_pic/cv2_pic_histogram.png)

四張圖的總圖：[cv2_pic.png](cv2_pic.png)
