"""Application configuration and upload helpers."""

from pathlib import Path
from typing import BinaryIO

from PIL import Image


SUPPORTED_UPLOAD_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]


def open_uploaded_image(uploaded_file: BinaryIO) -> Image.Image:
    """Validate and decode an uploaded image as RGB."""
    try:
        image = Image.open(uploaded_file)
        image.load()
    except (OSError, ValueError) as error:
        raise ValueError("The uploaded file is not a readable image.") from error
    return image.convert("RGB")


def project_root() -> Path:
    """Return the repository root based on this module's location."""
    return Path(__file__).resolve().parents[1]
