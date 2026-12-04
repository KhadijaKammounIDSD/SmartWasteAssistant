"""Model-agnostic inference for traditional models and the CNNs."""

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.dataset import load_image
from src.features.descriptors import extract_features
from src.models.cnn import load_model as load_cnn_model, prepare_input
from src.models.traditional import load_model as load_traditional_model
from src.inference.yolo import load_yolo_model


# Model name -> feature layout used during training (see scripts/train_classifiers.py).
MODEL_FEATURES = {
    "hsv_knn": "hsv",
    "hog_svm": "hog",
    "lbp_rf": "lbp",
    "combined_svm": "hsv+hog+lbp",
}
KERAS_MODELS = {"cnn", "transfer"}
TRADITIONAL_IMAGE_SIZE = (128, 128)


def model_paths(models_dir: str | Path) -> dict[str, Path]:
    root = Path(models_dir)
    return {
        "hsv_knn": root / "traditional" / "hsv_knn.joblib",
        "hog_svm": root / "traditional" / "hog_svm.joblib",
        "lbp_rf": root / "traditional" / "lbp_rf.joblib",
        "combined_svm": root / "traditional" / "combined_svm.joblib",
        "cnn": root / "cnn" / "waste_cnn.keras",
        "transfer": root / "cnn" / "waste_transfer.keras",
        "yolo": root / "yolo" / "best.pt",
    }


def predict_probabilities(
    image_path: str | Path,
    model: Any,
    model_name: str,
    image_size: tuple[int, int] = TRADITIONAL_IMAGE_SIZE,
) -> np.ndarray:
    """Return the class-probability vector for one image."""
    normalized_name = model_name.lower()
    if normalized_name in KERAS_MODELS:
        metadata = getattr(model, "waste_metadata", {"input_range": "0-1"})
        size = tuple(metadata.get("image_size", image_size))
        image = load_image(image_path, image_size=size, color="rgb")
        batch = prepare_input(image[None, ...], metadata)
        return np.asarray(model.predict(batch, verbose=0))[0]
    feature_type = MODEL_FEATURES.get(normalized_name)
    if feature_type is None:
        raise ValueError(f"Unsupported model name: {model_name}")
    image = load_image(image_path, image_size=image_size, color="rgb")
    return np.asarray(model.predict_proba(extract_features(image, feature_type)[None, :]))[0]


def predict_image(
    image_path: str | Path,
    model: Any,
    model_name: str,
    class_names: Sequence[str],
    image_size: tuple[int, int] = TRADITIONAL_IMAGE_SIZE,
) -> tuple[str, float]:
    """Predict a class and score using a fitted model."""
    probabilities = predict_probabilities(image_path, model, model_name, image_size)
    model_classes = getattr(model, "classes_", None)
    if model_classes is None:
        metadata = getattr(model, "waste_metadata", {})
        model_classes = metadata.get("classes", class_names)
    if len(probabilities) != len(model_classes):
        raise ValueError("Model output does not match the configured class list")
    index = int(np.argmax(probabilities))
    return str(model_classes[index]), float(probabilities[index])


def load_inference_model(model_name: str, models_dir: str | Path) -> Any:
    """Load a named saved model without training it."""
    paths = model_paths(models_dir)
    normalized_name = model_name.lower()
    try:
        model_path = paths[normalized_name]
    except KeyError as error:
        raise ValueError(f"Unsupported model name: {model_name}") from error
    if normalized_name in KERAS_MODELS:
        return load_cnn_model(model_path)
    if normalized_name == "yolo":
        return load_yolo_model(model_path)
    return load_traditional_model(model_path)
