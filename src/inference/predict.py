"""Model-agnostic inference for traditional models and the CNN."""

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.dataset import load_image
from src.features.descriptors import (
    extract_color_histogram,
    extract_hog,
    extract_lbp_histogram,
)
from src.models.cnn import load_model as load_cnn_model
from src.models.traditional import load_model as load_traditional_model
from src.inference.yolo import load_yolo_model


MODEL_FEATURES = {
    "hsv_knn": "hsv",
    "hog_svm": "hog",
    "lbp_rf": "lbp",
}


def _traditional_features(image: np.ndarray, feature_name: str) -> np.ndarray:
    if feature_name == "hsv":
        return extract_color_histogram(image, color_space="hsv")
    if feature_name == "hog":
        return extract_hog(image)
    if feature_name == "lbp":
        return extract_lbp_histogram(image)
    raise ValueError(f"Unsupported feature type: {feature_name}")


def predict_image(
    image_path: str | Path,
    model: Any,
    model_name: str,
    class_names: Sequence[str],
    image_size: tuple[int, int] = (128, 128),
) -> tuple[str, float]:
    """Predict a class and score using a fitted model."""
    image = load_image(image_path, image_size=image_size, color="rgb")
    normalized_name = model_name.lower()
    if normalized_name == "cnn":
        normalized_image = image.astype(np.float32) / 255.0
        probabilities = np.asarray(model.predict(normalized_image[None, ...], verbose=0))[0]
    else:
        feature_type = MODEL_FEATURES.get(normalized_name)
        if feature_type is None:
            raise ValueError(f"Unsupported model name: {model_name}")
        probabilities = np.asarray(model.predict_proba(
            _traditional_features(image, feature_type)[None, :]
        ))[0]
    index = int(np.argmax(probabilities))
    if index >= len(class_names):
        raise ValueError("Model output does not match the configured class list")
    return str(class_names[index]), float(probabilities[index])


def load_inference_model(model_name: str, models_dir: str | Path) -> Any:
    """Load a named saved model without training it."""
    root = Path(models_dir)
    paths = {
        "hsv_knn": root / "traditional" / "hsv_knn.joblib",
        "hog_svm": root / "traditional" / "hog_svm.joblib",
        "lbp_rf": root / "traditional" / "lbp_rf.joblib",
        "cnn": root / "cnn" / "waste_cnn.keras",
        "yolo": root / "yolo" / "best.pt",
    }
    try:
        model_path = paths[model_name.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported model name: {model_name}") from error
    normalized_name = model_name.lower()
    if normalized_name == "cnn":
        return load_cnn_model(model_path)
    if normalized_name == "yolo":
        return load_yolo_model(model_path)
    return load_traditional_model(model_path)
