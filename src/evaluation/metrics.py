"""Reusable classification metrics and plots."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_predictions(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Return aggregate and per-class classification metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_names, zero_division=0
    )
    report = classification_report(
        y_true, y_pred, labels=class_names, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "classification_report": pd.DataFrame(report).transpose(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_names),
    }


def plot_confusion_matrix(
    matrix,
    class_names: Sequence[str],
    output_path: str | Path | None = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot and optionally save a labeled confusion matrix."""
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=axis)
    axis.set(title=title, xlabel="Predicted label", ylabel="True label")
    figure.tight_layout()
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)


def plot_training_history(history: Any, output_path: str | Path | None = None) -> None:
    """Plot Keras training and validation accuracy/loss curves."""
    values = history.history
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(values.get("accuracy", []), label="train")
    axes[0].plot(values.get("val_accuracy", []), label="validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].plot(values.get("loss", []), label="train")
    axes[1].plot(values.get("val_loss", []), label="validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    for axis in axes:
        axis.legend()
    figure.tight_layout()
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)
