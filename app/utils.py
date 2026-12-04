"""Application configuration and upload helpers."""

from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageOps


SUPPORTED_UPLOAD_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]


def open_uploaded_image(uploaded_file: BinaryIO) -> Image.Image:
    """Validate and decode an uploaded image as upright RGB.

    Phone photos store pixels sideways plus an EXIF orientation tag. PIL ignores
    the tag, and the tag is lost when the image is re-saved for inference, so the
    rotation is applied here; otherwise the models see a sideways image.
    """
    try:
        image = Image.open(uploaded_file)
        image.load()
        image = ImageOps.exif_transpose(image)
    except (OSError, ValueError) as error:
        raise ValueError("The uploaded file is not a readable image.") from error
    return image.convert("RGB")


def project_root() -> Path:
    """Return the repository root based on this module's location."""
    return Path(__file__).resolve().parents[1]
