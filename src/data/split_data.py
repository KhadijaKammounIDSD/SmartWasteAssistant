"""TrashNet discovery and reproducible stratified split creation."""

from pathlib import Path
from typing import Sequence, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .dataset import SUPPORTED_EXTENSIONS, image_paths


def discover_dataset(
    dataset_root: str | Path,
    classes: Sequence[str],
) -> pd.DataFrame:
    """Discover readable image paths and labels under the expected class folders."""
    root = Path(dataset_root)
    rows = []
    missing = []
    for label in classes:
        class_dir = root / label
        if not class_dir.is_dir():
            missing.append(label)
            continue
        rows.extend({"filepath": str(path), "label": label} for path in image_paths(class_dir))
    if missing:
        raise FileNotFoundError(f"Missing class directories: {', '.join(missing)}")
    frame = pd.DataFrame(rows, columns=["filepath", "label"])
    if frame.empty:
        raise ValueError(f"No supported images found under {root}")
    return frame.sort_values(["label", "filepath"]).reset_index(drop=True)


def create_splits(
    frame: pd.DataFrame,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create non-overlapping stratified train, validation, and test manifests."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between 0 and 1")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1")
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_seed,
        stratify=frame["label"],
    )
    relative_validation = validation_size / (1.0 - test_size)
    train, validation = train_test_split(
        train,
        test_size=relative_validation,
        random_state=random_seed,
        stratify=train["label"],
    )
    return tuple(
        split.sort_values("filepath").reset_index(drop=True)
        for split in (train, validation, test)
    )


def validate_no_overlap(splits: Sequence[pd.DataFrame]) -> None:
    """Raise if any filepath occurs in more than one split."""
    paths = [set(split["filepath"]) for split in splits]
    for index, current in enumerate(paths):
        for other in paths[index + 1:]:
            overlap = current.intersection(other)
            if overlap:
                raise ValueError(f"Split overlap detected: {sorted(overlap)[:3]}")


def save_splits(
    splits: Sequence[pd.DataFrame],
    split_dir: str | Path,
    names: Sequence[str] = ("train", "validation", "test"),
) -> None:
    """Validate and save split manifests as CSV files."""
    if len(splits) != len(names):
        raise ValueError("The number of splits must match the number of names")
    validate_no_overlap(splits)
    output_dir = Path(split_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, name in zip(splits, names):
        split.to_csv(output_dir / f"{name}.csv", index=False)
