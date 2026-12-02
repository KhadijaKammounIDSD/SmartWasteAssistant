"""YOLO object-detection loading and prediction helpers."""

from pathlib import Path
import os
import shutil
from typing import Any, TypedDict


class Detection(TypedDict):
    class_name: str
    confidence: float
    box: list[float]


def ensure_ultralytics_font(project_root: str | Path) -> Path:
    """Provide Ultralytics a local font fallback instead of requiring a download."""
    root = Path(project_root).resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".ultralytics"))

    try:
        import matplotlib
        from ultralytics.utils import USER_CONFIG_DIR
    except ImportError as error:
        raise RuntimeError(
            "YOLO requires matplotlib and ultralytics. Install project dependencies "
            "with `pip install -r requirements.txt`."
        ) from error

    fallback_font = (
        Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    )
    if not fallback_font.is_file():
        raise FileNotFoundError(
            f"Unable to find the local Matplotlib fallback font: {fallback_font}"
        )

    destination = USER_CONFIG_DIR / "Arial.ttf"
    if not destination.is_file():
        try:
            USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fallback_font, destination)
        except OSError as error:
            raise RuntimeError(
                f"Unable to prepare Ultralytics' local font at {destination}: {error}"
            ) from error
    return destination


def load_yolo_model(weights_path: str | Path) -> Any:
    """Load a trained YOLO detector from a weights file."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {path}. Train the detector with "
            "notebooks/07_yolo_detection.ipynb and place best.pt there."
        )

    ensure_ultralytics_font(path.parents[2])
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "YOLO inference requires ultralytics. Install project dependencies "
            "with `pip install -r requirements.txt`."
        ) from error
    return YOLO(str(path))


def predict_yolo_image(
    image_path: str | Path,
    model: Any,
    confidence_threshold: float = 0.25,
) -> tuple[list[Detection], Any]:
    """Return detected class names, confidence scores, boxes, and the raw result."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")

    results = model.predict(
        source=str(image_path),
        conf=confidence_threshold,
        verbose=False,
    )
    if not results:
        return [], None

    result = results[0]
    detections: list[Detection] = []
    if result.boxes is None:
        return detections, result

    names = result.names
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        class_name = names[class_id]
        if not isinstance(class_name, str):
            class_name = str(class_name)
        detections.append({
            "class_name": class_name,
            "confidence": float(box.conf[0].item()),
            "box": [float(value) for value in box.xyxy[0].tolist()],
        })
    return detections, result
