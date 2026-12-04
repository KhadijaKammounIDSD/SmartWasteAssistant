"""Keras CNN builders, training helpers, and model persistence.

Design rules that keep training and inference consistent:

* Models take raw RGB pixels in ``[0, 255]`` (float32). Any rescaling or
  backbone-specific preprocessing is a layer *inside* the model, so the app
  cannot apply the wrong normalization.
* Augmentation is also a layer inside the model. Keras applies it to every
  training batch with fresh randomness and disables it automatically for
  ``predict``/``evaluate``.
* Each saved ``.keras`` file gets a ``.json`` sidecar recording the class order,
  input size, and expected pixel range.
"""

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


METADATA_SUFFIX = ".json"
# Files saved before this module existed expected pixels scaled to [0, 1].
LEGACY_METADATA = {"input_range": "0-1", "image_size": [128, 128]}


def _tf():
    import tensorflow as tf  # Imported lazily: TensorFlow is slow to import.
    return tf


def build_augmentation(strength: float = 1.0, seed: int = 42):
    """Training-only augmentation suited to isolated-object photos.

    Materials keep their identity under flips, small rotations, zoom/crop, and
    moderate lighting changes. Hue shifts are avoided because colour is a real
    cue (for example brown cardboard vs. white paper).
    """
    tf = _tf()
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.08 * strength, fill_mode="reflect", seed=seed),
        layers.RandomZoom((-0.15 * strength, 0.1 * strength), fill_mode="reflect", seed=seed),
        layers.RandomTranslation(0.08 * strength, 0.08 * strength, fill_mode="reflect", seed=seed),
        layers.RandomBrightness(0.15 * strength, value_range=(0, 255), seed=seed),
        layers.RandomContrast(0.15 * strength, seed=seed),
    ], name="augmentation")


def build_cnn(
    image_size: tuple[int, int] = (128, 128),
    num_classes: int = 6,
    learning_rate: float = 1e-3,
    augment: bool = True,
):
    """Baseline CNN trained from scratch (expects raw ``[0, 255]`` input)."""
    tf = _tf()
    layers = tf.keras.layers
    width, height = image_size
    inputs = tf.keras.Input(shape=(height, width, 3), name="image")
    x = build_augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 255.0)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="waste_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


BACKBONES = {
    # EfficientNetV2 models include their own [0, 255] -> model-range rescaling.
    "efficientnetv2b0": "EfficientNetV2B0",
    "efficientnetv2b1": "EfficientNetV2B1",
    "efficientnetv2s": "EfficientNetV2S",
    # MobileNetV2 expects [-1, 1]; a Rescaling layer is added in the model.
    "mobilenetv2": "MobileNetV2",
}


def build_transfer_model(
    num_classes: int = 6,
    image_size: tuple[int, int] = (224, 224),
    backbone: str = "efficientnetv2b0",
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    augment: bool = True,
    weights: str | None = "imagenet",
):
    """ImageNet-pretrained backbone with a new classification head.

    Returns ``(model, base_model)``. The backbone starts frozen; call
    :func:`unfreeze_backbone` for the fine-tuning stage. The backbone always runs
    with ``training=False`` so its BatchNorm statistics stay fixed, which is the
    recommended setting for fine-tuning on a small dataset.
    """
    tf = _tf()
    layers = tf.keras.layers
    key = backbone.lower()
    if key not in BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(BACKBONES)}")
    width, height = image_size
    constructor = getattr(tf.keras.applications, BACKBONES[key])
    base_model = constructor(
        include_top=False,
        weights=weights,
        input_shape=(height, width, 3),
        pooling=None,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(height, width, 3), name="image")
    x = build_augmentation()(inputs) if augment else inputs
    if key == "mobilenetv2":
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name=f"waste_{key}")
    compile_model(model, learning_rate)
    return model, base_model


def compile_model(model, learning_rate: float) -> None:
    tf = _tf()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def unfreeze_backbone(model, base_model, num_layers: int | None = None,
                      learning_rate: float = 2e-5) -> None:
    """Unfreeze the top ``num_layers`` backbone layers (all when ``None``).

    BatchNormalization layers stay frozen. The model is recompiled with a small
    learning rate so the pretrained features are adjusted, not destroyed.
    """
    tf = _tf()
    base_model.trainable = True
    trainable_from = 0 if num_layers is None else max(0, len(base_model.layers) - num_layers)
    for index, layer in enumerate(base_model.layers):
        is_batch_norm = isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = index >= trainable_from and not is_batch_norm
    compile_model(model, learning_rate)


def make_dataset(images: np.ndarray, labels: np.ndarray, batch_size: int = 32,
                 shuffle: bool = False, seed: int = 42):
    """Batched ``tf.data`` pipeline from uint8 images and integer labels."""
    tf = _tf()
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size).map(
        lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def balanced_class_weights(labels: Sequence[int], num_classes: int) -> dict[int, float]:
    """Inverse-frequency class weights (``trash`` is ~5% of TrashNet)."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64)
    weights = len(labels) / (num_classes * np.maximum(counts, 1.0))
    return {index: float(weight) for index, weight in enumerate(weights)}


def default_callbacks(
    checkpoint_path: str | Path,
    patience: int = 8,
    monitor: str = "val_loss",
    reduce_lr_patience: int | None = 3,
) -> list[Any]:
    """Early stopping (restoring the best weights), checkpointing, LR decay."""
    tf = _tf()
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "min" if "loss" in monitor else "max"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, mode=mode, patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(destination), monitor=monitor, mode=mode, save_best_only=True
        ),
    ]
    if reduce_lr_patience:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, mode=mode, factor=0.3, patience=reduce_lr_patience, min_lr=1e-7
        ))
    return callbacks


def metadata_path(model_path: str | Path) -> Path:
    return Path(model_path).with_suffix(METADATA_SUFFIX)


def save_model(model, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Save a Keras model and, when given, its preprocessing metadata sidecar."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    if metadata is not None:
        metadata_path(destination).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Read a model's sidecar; files without one use the legacy ``[0, 1]`` input."""
    sidecar = metadata_path(path)
    if sidecar.is_file():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    return dict(LEGACY_METADATA)


def load_model(path: str | Path):
    """Load a saved Keras model; its metadata is attached as ``model.waste_metadata``."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Model not found: {source}. Train it with scripts/train_classifiers.py "
            "or notebooks/05_cnn_classification.ipynb."
        )
    tf = _tf()
    model = tf.keras.models.load_model(source)
    model.waste_metadata = load_metadata(source)
    return model


def prepare_input(images: np.ndarray, metadata: dict[str, Any]) -> np.ndarray:
    """Convert uint8 RGB images to the pixel range the saved model expects."""
    array = np.asarray(images, dtype=np.float32)
    if metadata.get("input_range", "0-255") == "0-1":
        array = array / 255.0
    return array
