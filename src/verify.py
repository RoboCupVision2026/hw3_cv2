"""作业自检脚本：验证关键算法、边界情况和结果文件。

用法：
    python src/verify.py

自检会检查：
  1. 手写 Sobel 与 cv2.Sobel 在相同边界条件下逐像素一致；
  2. 45°/135° 的 NMS 邻域没有取反；
  3. 滞后阈值不会把图像上下/左右边界错误连通；
  4. Canny 的常量图退化情况和输出类型；
  5. Harris 对平坦区、边缘和角点响应的基本性质；
  6. 直方图均衡化与 cv2.equalizeHist 在测试图上的映射关系；
  7. 四张结果图是否已经生成。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    gaussian_kernel,
    setup_plot,
    sobel_gradient,
)
from task2_canny import (  # noqa: E402
    STRONG,
    WEAK,
    canny_manual,
    hysteresis,
    non_max_suppression,
)
from task3_harris import find_corners, harris_response  # noqa: E402
from task4_histeq import histogram_equalization  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def test_gaussian() -> None:
    kernel = gaussian_kernel(5, 1.0)
    require(np.allclose(kernel.sum(), 1.0), "高斯核已归一化")
    require(
        np.allclose(kernel, kernel.T) and np.allclose(kernel, kernel[::-1, ::-1]),
        "高斯核关于中心对称",
    )


def test_sobel(gray: np.ndarray) -> None:
    gx, gy, magnitude, angle = sobel_gradient(gray)
    border = cv2.BORDER_REFLECT_101
    cv_gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=border)
    cv_gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, borderType=border)
    cv_mag = cv2.magnitude(cv_gx, cv_gy)

    require(
        np.allclose(gx, cv_gx, atol=1e-9)
        and np.allclose(gy, cv_gy, atol=1e-9)
        and np.allclose(magnitude, cv_mag, atol=1e-9),
        "手写 Sobel 与 cv2.Sobel 在 BORDER_REFLECT_101 下逐像素一致",
    )
    require(angle.min() >= 0 and angle.max() < 180, "梯度方向落在 [0, 180)")

    # 竖直边缘：Gx 有响应，Gy 应为 0；水平边缘则相反。
    vertical = np.zeros((21, 21), dtype=np.uint8)
    vertical[:, 10:] = 255
    vx, vy, _, _ = sobel_gradient(vertical)
    require(
        np.max(np.abs(vx)) > 0 and np.max(np.abs(vy)) < 1e-9,
        "竖直边缘只触发 Gx（x 方向梯度）",
    )

    horizontal = np.zeros((21, 21), dtype=np.uint8)
    horizontal[10:, :] = 255
    hx, hy, _, _ = sobel_gradient(horizontal)
    require(
        np.max(np.abs(hy)) > 0 and np.max(np.abs(hx)) < 1e-9,
        "水平边缘只触发 Gy（y 方向梯度）",
    )


def test_nms_directions() -> None:
    def suppressed(angle: float, di: int, dj: int) -> bool:
        magnitude = np.zeros((5, 5), dtype=np.float64)
        magnitude[2, 2] = 10.0
        magnitude[2 + di, 2 + dj] = 20.0
        angle_map = np.full((5, 5), angle, dtype=np.float64)
        result = non_max_suppression(magnitude, angle_map)
        return float(result[2, 2]) == 0.0

    require(
        suppressed(0, 0, -1) and suppressed(0, 0, 1),
        "NMS 的 0° 分支比较左右邻居",
    )
    require(
        suppressed(45, 1, 1) and suppressed(45, -1, -1),
        "NMS 的 45° 分支比较右下—左上邻居",
    )
    require(
        suppressed(90, -1, 0) and suppressed(90, 1, 0),
        "NMS 的 90° 分支比较上下邻居",
    )
    require(
        suppressed(135, -1, 1) and suppressed(135, 1, -1),
        "NMS 的 135° 分支比较右上—左下邻居",
    )

    magnitude = np.zeros((5, 5), dtype=np.float64)
    magnitude[2, 2] = 10.0
    result = non_max_suppression(magnitude, np.zeros((5, 5)))
    require(float(result[2, 2]) == 10.0, "NMS 保留没有更强邻居的局部极大值")


def test_hysteresis() -> None:
    # 强边缘在 (4,4)，弱边缘在 (0,0)：二者不是 8 邻域相邻，
    # 正确的补边实现不能因为负索引回绕把它们连起来。
    edge = np.zeros((5, 5), dtype=np.uint8)
    edge[4, 4] = STRONG
    edge[0, 0] = WEAK
    result = hysteresis(edge)
    require(
        int(result[0, 0]) == 0 and int(result[4, 4]) == STRONG,
        "滞后阈值不会跨图像边界错误连接",
    )

    edge = np.zeros((5, 5), dtype=np.uint8)
    edge[2, 2] = STRONG
    edge[2, 3] = WEAK
    edge[4, 4] = WEAK
    result = hysteresis(edge)
    require(
        int(result[2, 3]) == STRONG and int(result[4, 4]) == 0,
        "与强边缘 8 邻域连通的弱边缘被保留，孤立弱边缘被删除",
    )


def test_canny(gray: np.ndarray) -> None:
    smoothed, magnitude, nms, thresholded, edges, low, high = canny_manual(gray)
    require(
        smoothed.shape == gray.shape and edges.shape == gray.shape,
        "Canny 各阶段与输入尺寸一致",
    )
    require(
        set(np.unique(edges).tolist()) <= {0, 255},
        "Canny 最终结果是二值图（0/255）",
    )
    require(low > 0 and high > low, "Canny 自适应阈值满足 high > low > 0")
    require(
        int(np.count_nonzero(edges)) > 5000,
        "xjtu_gate.png 上检测到足够多的边缘像素",
    )

    # 常量图没有梯度，不能退化成“全图强边缘”。
    constant = np.full((21, 21), 128, dtype=np.uint8)
    _, _, _, _, flat_edges, flat_low, flat_high = canny_manual(constant)
    require(
        flat_low == 0 and flat_high == 0 and not flat_edges.any(),
        "常量图的 Canny 输出全 0，不存在退化误检",
    )

    # 与同一张平滑图、同一组阈值下的 cv2.Canny 做数量级核对。
    # 不做逐像素相等要求：OpenCV 的 NMS 和高斯细节与教学版实现不同。
    smoothed_u8 = np.clip(np.rint(smoothed), 0, 255).astype(np.uint8)
    cv_edges = cv2.Canny(smoothed_u8, low, high, L2gradient=True)
    manual_count = int(np.count_nonzero(edges))
    cv_count = int(np.count_nonzero(cv_edges))
    relative = abs(manual_count - cv_count) / max(cv_count, 1)
    print(f"[INFO] 手动边缘像素={manual_count}, cv2={cv_count}, 相对差={relative:.3%}")
    require(relative < 0.10, "手写 Canny 与 OpenCV 对照的边缘数量在 10% 内")


def test_harris() -> None:
    flat = np.full((31, 31), 100, dtype=np.uint8)
    flat_R = harris_response(flat)
    require(float(np.max(np.abs(flat_R))) < 1e-6, "平坦区域的 Harris 响应为 0")
    corners, threshold = find_corners(flat_R)
    require(not corners and threshold == 0.0, "平坦区域不产生角点")

    # 阶跃边缘：结构张量只有一个主方向，R 应为负（或 0）。
    edge = np.zeros((31, 31), dtype=np.uint8)
    edge[:, 15:] = 255
    edge_R = harris_response(edge)
    require(float(edge_R.max()) <= 1e-6, "直线边缘的 Harris 响应不为正")

    # 白色方块：四个角应得到正响应。
    box = np.zeros((41, 41), dtype=np.uint8)
    box[10:31, 10:31] = 255
    box_R = harris_response(box)
    require(float(box_R.max()) > 0, "方块角点产生正 Harris 响应")
    box_corners, _ = find_corners(box_R, ratio=0.1, neighborhood=5)
    require(len(box_corners) >= 4, "方块至少检测到 4 个角点")

    corners, threshold = find_corners(box_R, ratio=0.1, neighborhood=5)
    require(threshold > 0, "角点阈值随最大响应自适应")


def test_histeq(gray: np.ndarray) -> None:
    equalized, hist, cdf, lut = histogram_equalization(gray)
    require(
        int(hist.sum()) == gray.size,
        "直方图计数之和等于像素总数",
    )
    require(
        cdf.shape == (256,) and np.isclose(cdf[-1], 1.0),
        "CDF 维度为 256 且最终值为 1",
    )
    require(
        np.all(np.diff(lut.astype(np.int16)) >= 0),
        "均衡化查找表单调不减",
    )
    require(
        equalized.shape == gray.shape and equalized.dtype == np.uint8,
        "均衡化输出尺寸和类型正确",
    )

    cv_equalized = cv2.equalizeHist(gray)
    diff = int(
        np.abs(equalized.astype(np.int16) - cv_equalized.astype(np.int16)).max()
    )
    require(diff == 0, "xjtu_gate.png 上课件公式结果与 cv2.equalizeHist 一致")

    # 低对比度图用于验证 cdf_min 口径：OpenCV 会做 cdf_min 平移。
    low = cv2.imread(str(ROOT / "data" / "low_contrast.png"), cv2.IMREAD_GRAYSCALE)
    require(low is not None, "低对比度测试图存在")
    low_cv = cv2.equalizeHist(low)
    low_match, _, _, _ = histogram_equalization(low, subtract_cdf_min=True)
    diff_low = int(
        np.abs(low_match.astype(np.int16) - low_cv.astype(np.int16)).max()
    )
    require(diff_low == 0, "减 cdf_min 口径在低对比度图上与 OpenCV 一致")


def test_results() -> None:
    names = [
        "task1_sobel.png",
        "task2_canny.png",
        "task3_harris.png",
        "task4_histeq.png",
    ]
    for name in names:
        path = ROOT / "results" / name
        require(
            path.exists() and path.stat().st_size > 10_000,
            f"结果图已生成：{name}",
        )


def main() -> None:
    setup_plot()
    gray = cv2.imread(str(ROOT / "data" / "xjtu_gate.png"), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError("data/xjtu_gate.png 不存在")

    test_gaussian()
    test_sobel(gray)
    test_nms_directions()
    test_hysteresis()
    test_canny(gray)
    test_harris()
    test_histeq(gray)
    test_results()
    print("\n全部自检通过。")


if __name__ == "__main__":
    main()
