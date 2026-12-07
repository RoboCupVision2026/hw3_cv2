"""
运行示例：
    python main.py --image images/test.jpg
结果会自动保存到 outputs/ 文件夹。
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from algorithms import (
    sobel_filter,
    canny_manual,
    harris_manual,
    histogram_equalization_manual,
)


def save_gray_comparison(original,result,title,output_path):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(original,cmap="gray")
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(result,cmap="gray")
    plt.title(title)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path,dpi=160, bbox_inches="tight")
    plt.close()


def main():
    parser=argparse.ArgumentParser(description="图像处理算法作业")
    parser.add_argument("--image",required=True,help="输入图片路径，例如 images/test.jpg")
    args=parser.parse_args()

    image_path=Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"找不到图片：{image_path.resolve()}")

    image=cv2.imread(str(image_path))
    if image is None:
        raise ValueError("OpenCV 无法读取该图片，请确认图片格式和路径。")

    output_dir=Path("outputs")
    output_dir.mkdir(exist_ok=True)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

    # 任务一：Sobel梯度算子
    sobel,gx,gy=sobel_filter(image)
    cv2.imwrite(str(output_dir/"01_sobel.png"),sobel)
    save_gray_comparison(gray,sobel,"Sobel Gradient",output_dir/"01_sobel_compare.png")

    # 任务二：Canny
    canny, thin, thresholded=canny_manual(image)
    cv2.imwrite(str(output_dir/ "02_canny.png"),canny)
    cv2.imwrite(str(output_dir/ "02_canny_nms.png"),
                cv2.normalize(thin, None, 0, 255, cv2.NORM_MINMAX).astype("uint8"))
    save_gray_comparison(gray,canny,"Manual Canny",output_dir/ "02_canny_compare.png")

    # 任务三：Harris
    harris_vis, response,corners=harris_manual(image)
    cv2.imwrite(str(output_dir/ "03_harris.png"), harris_vis)
    response_vis = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    cv2.imwrite(str(output_dir / "03_harris_response.png"), response_vis)

    # 任务四：直方图均衡化
    equalized, hist_before, hist_after = histogram_equalization_manual(image)
    cv2.imwrite(str(output_dir / "04_hist_equalization.png"), equalized)

    # 输出
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(hist_before)
    plt.title("Histogram Before")
    plt.xlim(0,255)
    plt.xlabel("Gray level")
    plt.ylabel("Pixel count")

    plt.subplot(1,2,2)
    plt.plot(hist_after)
    plt.title("Histogram After")
    plt.xlim(0,255)
    plt.xlabel("Gray level")
    plt.ylabel("Pixel count")
    plt.tight_layout()
    plt.savefig(output_dir/ "04_histograms.png",dpi=160,bbox_inches="tight")
    plt.close()

    save_gray_comparison(gray, equalized,"Histogram Equalization",
                         output_dir /"04_hist_equalization_compare.png")

    print("处理完成！结果已保存到 outputs/ 文件夹。")
    print(f"Sobel 输出：{(output_dir/'01_sobel.png').resolve()}")
    print(f"Canny 输出：{(output_dir/'02_canny.png').resolve()}")
    print(f"Harris 输出：{(output_dir/'03_harris.png').resolve()}")
    print(f"直方图均衡化输出：{(output_dir /'04_hist_equalization.png').resolve()}")
    print(f"Harris 检测到的角点数量：{int(corners.sum())}")


if __name__=="__main__":
    main()
