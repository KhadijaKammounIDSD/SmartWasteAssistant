"""Shared image and split-manifest loading helpers."""

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_split(split_path: str | Path) -> pd.DataFrame:
    """Read and validate a split CSV containing filepath and label columns."""
    frame = pd.read_csv(split_path)
    required = {"filepath", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Split file is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Split file contains no rows: {split_path}")
    return frame


def load_image(
    path: str | Path,
    image_size: Optional[Tuple[int, int]] = None,
    color: str = "rgb",
) -> np.ndarray:
    """Load an image, optionally resize it, and return a consistent color format."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    if image_size is not None:
        width, height = image_size
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    normalized_color = color.lower()
    if normalized_color == "rgb":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif normalized_color == "bgr":
        pass
    elif normalized_color == "gray":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("color must be one of: rgb, bgr, gray")
    return image


def load_images(
    frame: pd.DataFrame,
    image_size: Optional[Tuple[int, int]] = None,
    color: str = "rgb",
    normalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load all manifest images and return an image tensor plus integer labels."""
    images = [
        load_image(path, image_size=image_size, color=color)
        for path in frame["filepath"]
    ]
    labels = frame["label"].to_numpy()
    array = np.stack(images)
    if normalize:
        array = array.astype(np.float32) / 255.0
    return array, labels


def image_paths(root: str | Path, extensions: Iterable[str] = SUPPORTED_EXTENSIONS) -> list[Path]:
    """Return supported image paths recursively below a dataset root."""
    root_path = Path(root)
    allowed = {extension.lower() for extension in extensions}
    return sorted(
        path for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )
