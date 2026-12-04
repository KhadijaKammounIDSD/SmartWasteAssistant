"""Fixed-length color, HOG, and LBP feature extraction."""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_color_histogram(
    image: np.ndarray,
    color_space: str = "hsv",
    bins: int = 32,
) -> np.ndarray:
    """Return concatenated, independently normalized channel histograms."""
    if bins <= 0:
        raise ValueError("bins must be positive")
    converted = image
    if color_space.lower() == "hsv":
        converted = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        ranges = [(0, 180), (0, 256), (0, 256)]
    elif color_space.lower() == "rgb":
        ranges = [(0, 256)] * 3
    else:
        raise ValueError("color_space must be rgb or hsv")
    histograms = [
        cv2.normalize(
            cv2.calcHist([converted], [channel], None, [bins], list(ranges[channel])),
            None,
            alpha=0,
            beta=1,
            norm_type=cv2.NORM_MINMAX,
        ).flatten()
        for channel in range(3)
    ]
    return np.concatenate(histograms).astype(np.float32)


def extract_hog(
    image: np.ndarray,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
    orientations: int = 9,
) -> np.ndarray:
    """Return a flattened HOG descriptor from an RGB image."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    return hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def extract_lbp_histogram(
    image: np.ndarray,
    points: int = 24,
    radius: int = 3,
) -> np.ndarray:
    """Return a normalized uniform-pattern LBP histogram."""
    if points <= 0 or radius <= 0:
        raise ValueError("points and radius must be positive")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    lbp = local_binary_pattern(gray, points, radius, method="uniform")
    bins = points + 2
    histogram, _ = np.histogram(lbp.ravel(), bins=np.arange(0, bins + 1), range=(0, bins))
    total = histogram.sum()
    return (histogram / total if total else histogram).astype(np.float32)


FEATURE_EXTRACTORS = {
    "hsv": lambda image: extract_color_histogram(image, color_space="hsv"),
    "hog": extract_hog,
    "lbp": extract_lbp_histogram,
}


def extract_features(image: np.ndarray, kind: str) -> np.ndarray:
    """Extract one descriptor (``"hsv"``) or a concatenation (``"hsv+hog+lbp"``).

    Training, evaluation, and the app all call this function so the feature
    layout is identical everywhere.
    """
    parts = [part.strip().lower() for part in kind.split("+")]
    unknown = [part for part in parts if part not in FEATURE_EXTRACTORS]
    if unknown:
        raise ValueError(f"Unsupported feature type(s): {unknown}")
    return np.concatenate([FEATURE_EXTRACTORS[part](image) for part in parts]).astype(np.float32)
