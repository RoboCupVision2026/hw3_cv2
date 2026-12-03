from pathlib import Path

import cv2
import matplotlib.pyplot as plt


IMAGE_PATH = Path(__file__).resolve().parent.parent / "test4.jpg"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "output" / "test4_sobel.png"


def main() -> None:
    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {IMAGE_PATH}")

    gradient_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    sobel_x = cv2.convertScaleAbs(gradient_x)
    sobel_y = cv2.convertScaleAbs(gradient_y)
    sobel_combined = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

    figure, axes = plt.subplots(1, 4, figsize=(16, 5))
    results = (
        (image, "Original (grayscale)"),
        (sobel_x, "Sobel X"),
        (sobel_y, "Sobel Y"),
        (sobel_combined, "Combined Sobel"),
    )
    for axis, (result, title) in zip(axes, results):
        axis.imshow(result, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")

    figure.suptitle("Sobel Edge Filtering")
    figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
