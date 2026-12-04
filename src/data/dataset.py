"""Shared image and split-manifest loading helpers."""

import os
from pathlib import Path, PureWindowsPath
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT_ENV = "TRASHNET_ROOT"


def default_dataset_roots() -> list[Path]:
    """Candidate TrashNet roots, most specific first.

    The committed manifests contain absolute paths from the machine that created
    them. These roots let the same manifests work on any machine that has the
    TrashNet ``dataset-resized`` folder (one sub-folder per class).
    """
    roots = []
    if os.environ.get(DATASET_ROOT_ENV):
        roots.append(Path(os.environ[DATASET_ROOT_ENV]))
    roots.append(PROJECT_ROOT / "data" / "raw" / "trashnet")
    roots.append(PROJECT_ROOT / "data" / "raw" / "trashnet" / "dataset-resized")
    kaggle_cache = (
        Path.home() / ".cache" / "kagglehub" / "datasets" / "feyzazkefe" / "trashnet"
    )
    if kaggle_cache.is_dir():
        roots.extend(sorted(kaggle_cache.glob("versions/*/dataset-resized"), reverse=True))
    return roots


def resolve_image_path(
    filepath: str,
    label: str,
    dataset_roots: Sequence[Path],
) -> Path:
    """Return an existing path for a manifest row, remapping foreign absolute paths.

    The manifest path is used as-is when it exists. Otherwise the row is looked up
    as ``<root>/<label>/<file name>`` under each candidate dataset root.
    """
    original = Path(filepath)
    if not original.is_absolute():
        original = PROJECT_ROOT / original
    if original.is_file():
        return original
    # Manifests written on Windows use backslashes; parse them on any OS.
    file_name = PureWindowsPath(filepath).name if "\\" in filepath else Path(filepath).name
    for root in dataset_roots:
        candidate = Path(root) / label / file_name
        if candidate.is_file():
            return candidate
    return original


def read_split(
    split_path: str | Path,
    dataset_root: str | Path | None = None,
    resolve_paths: bool = True,
) -> pd.DataFrame:
    """Read and validate a split CSV containing filepath and label columns.

    With ``resolve_paths`` (the default), file paths that do not exist on this
    machine are remapped to ``dataset_root`` (or the default candidate roots,
    including the ``TRASHNET_ROOT`` environment variable) by label and file name.
    The split membership itself never changes.
    """
    frame = pd.read_csv(split_path)
    required = {"filepath", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Split file is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Split file contains no rows: {split_path}")
    if resolve_paths:
        roots = [Path(dataset_root)] if dataset_root is not None else default_dataset_roots()
        frame = frame.copy()
        frame["filepath"] = [
            str(resolve_image_path(str(path), str(label), roots))
            for path, label in zip(frame["filepath"], frame["label"])
        ]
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
