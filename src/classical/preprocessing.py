"""OpenCV preprocessing operations used for visual analysis."""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB or BGR image to grayscale."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a grayscale image or a three-channel image")
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to HSV."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian smoothing with an odd positive kernel size."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply a median filter with an odd positive kernel size."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    return cv2.medianBlur(image, kernel_size)


def apply_threshold(
    grayscale: np.ndarray,
    threshold: int = 127,
    adaptive: bool = False,
    block_size: int = 11,
    constant: int = 2,
) -> np.ndarray:
    """Apply binary global or adaptive thresholding."""
    gray = to_grayscale(grayscale)
    if adaptive:
        if block_size <= 1 or block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer greater than one")
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, block_size, constant,
        )
    _, result = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return result


def apply_morphology(
    binary: np.ndarray,
    operation: str,
    kernel_size: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Apply erosion, dilation, opening, or closing to a binary image."""
    if kernel_size <= 0 or iterations <= 0:
        raise ValueError("kernel_size and iterations must be positive")
    operations = {
        "erosion": cv2.MORPH_ERODE,
        "dilation": cv2.MORPH_DILATE,
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
    }
    if operation.lower() not in operations:
        raise ValueError(f"operation must be one of: {', '.join(operations)}")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.morphologyEx(
        binary, operations[operation.lower()], kernel, iterations=iterations
    )


def find_and_draw_contours(
    binary: np.ndarray,
    image: np.ndarray,
    min_area: float = 0.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Find external contours and draw those meeting the minimum area."""
    contours, _ = cv2.findContours(
        to_grayscale(binary), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    selected = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
    output = image.copy()
    cv2.drawContours(output, selected, -1, (255, 0, 0), 2)
    return output, selected
