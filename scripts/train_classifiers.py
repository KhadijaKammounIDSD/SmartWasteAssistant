"""Train and select the TrashNet classifiers on the fixed splits.

Model selection uses the validation split only. The held-out test split is
evaluated only when ``--evaluate-test`` is passed; run that once, after all
choices are final, and report the numbers it writes.

Examples (from the project root)::

    python scripts/train_classifiers.py --models traditional
    python scripts/train_classifiers.py --models transfer --backbone efficientnetv2b0
    python scripts/train_classifiers.py --models traditional cnn transfer --evaluate-test

If the TrashNet paths in data/splits/*.csv do not exist on this machine, pass
``--dataset-root`` (the folder containing cardboard/, glass/, ...) or set the
TRASHNET_ROOT environment variable.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_image, read_split  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    evaluate_predictions,
    plot_confusion_matrix,
    plot_training_history,
)
from src.features.descriptors import extract_features  # noqa: E402
from src.inference.predict import MODEL_FEATURES, TRADITIONAL_IMAGE_SIZE, model_paths  # noqa: E402
from src.models import traditional  # noqa: E402

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}
SPLITS = ("train", "validation", "test")
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Traditional experiments: (model name, display name, estimator family).
TRADITIONAL_EXPERIMENTS = [
    ("hsv_knn", "HSV histogram + KNN", "knn"),
    ("hog_svm", "HOG + SVM", "svm"),
    ("lbp_rf", "LBP + Random Forest", "random_forest"),
    ("combined_svm", "HSV + HOG + LBP + SVM", "svm"),
]
DISPLAY_NAMES = {name: display for name, display, _ in TRADITIONAL_EXPERIMENTS}
DISPLAY_NAMES.update({"cnn": "CNN (from scratch)", "transfer": "CNN transfer learning"})


def log(message: str) -> None:
    print(message, flush=True)


def load_frames(dataset_root: Path | None) -> dict[str, pd.DataFrame]:
    frames = {
        name: read_split(PROJECT_ROOT / "data" / "splits" / f"{name}.csv", dataset_root)
        for name in SPLITS
    }
    missing = [path for frame in frames.values() for path in frame["filepath"]
               if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} TrashNet images are missing (first: {missing[0]}). "
            "Pass --dataset-root or set TRASHNET_ROOT to the folder that contains "
            "the six class folders."
        )
    return frames


def summarize(name: str, y_true, y_pred, split: str) -> dict:
    metrics = evaluate_predictions(y_true, y_pred, CLASSES)
    plot_confusion_matrix(
        metrics["confusion_matrix"], CLASSES,
        FIGURES_DIR / f"{name}_{split}_confusion.png",
        f"{DISPLAY_NAMES[name]} - {split}",
    )
    return {
        "Model": DISPLAY_NAMES[name],
        "Accuracy": metrics["accuracy"],
        "Macro-F1": metrics["macro_f1"],
        "Macro Precision": metrics["macro_precision"],
        "Macro Recall": metrics["macro_recall"],
        "report": metrics["classification_report"],
    }


# --------------------------------------------------------------------------- #
# Traditional models
# --------------------------------------------------------------------------- #
def feature_matrices(frames, kinds):
    """Extract each base descriptor once per image; combos are concatenations."""
    base_kinds = sorted({part for kind in kinds for part in kind.split("+")})
    matrices = {}
    for split, frame in frames.items():
        rows = {kind: [] for kind in base_kinds}
        for path in frame["filepath"]:
            image = load_image(path, TRADITIONAL_IMAGE_SIZE, "rgb")
            for kind in base_kinds:
                rows[kind].append(extract_features(image, kind))
        base = {kind: np.vstack(values) for kind, values in rows.items()}
        matrices[split] = {
            kind: np.hstack([base[part] for part in kind.split("+")]) for kind in kinds
        }
    return matrices


def train_traditional(frames, model_names: list[str] | None = None) -> list[str]:
    experiments = [
        experiment for experiment in TRADITIONAL_EXPERIMENTS
        if model_names is None or experiment[0] in model_names
    ]
    kinds = sorted({MODEL_FEATURES[name] for name, _, _ in experiments})
    start = time.time()
    matrices = feature_matrices({s: frames[s] for s in ("train", "validation")}, kinds)
    log(f"Extracted hand-crafted features in {time.time() - start:.0f}s")
    y_train = frames["train"]["label"].to_numpy()
    y_val = frames["validation"]["label"].to_numpy()
    selections = []
    for name, display, family in experiments:
        kind = MODEL_FEATURES[name]
        x_train, x_val = matrices["train"][kind], matrices["validation"][kind]
        best = None
        for params in traditional.PARAM_GRIDS[family]:
            if name == "combined_svm":
                params = {**params, "pca_components": 0.95}
            model = traditional.BUILDERS[family](**params)
            model.fit(x_train, y_train)
            predictions = model.predict(x_val)
            score = evaluate_predictions(y_val, predictions, CLASSES)["macro_f1"]
            log(f"  {display:28s} {params} -> validation macro-F1 {score:.4f}")
            if best is None or score > best[0]:
                best = (score, params, model, predictions)
        score, params, model, predictions = best
        traditional.save_model(model, model_paths(MODELS_DIR)[name])
        row = summarize(name, y_val, predictions, "validation")
        log(f"Selected {display}: {params} (validation acc {row['Accuracy']:.4f}, "
            f"macro-F1 {row['Macro-F1']:.4f})")
        selections.append({"model": name, "params": json.dumps(params),
                           "validation_accuracy": row["Accuracy"],
                           "validation_macro_f1": row["Macro-F1"]})
    tables = REPORTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selections).to_csv(tables / "traditional_model_selection.csv", index=False)
    return [name for name, _, _ in experiments]


# --------------------------------------------------------------------------- #
# Keras models
# --------------------------------------------------------------------------- #
def load_arrays(frame, image_size):
    images = np.stack([load_image(path, image_size, "rgb") for path in frame["filepath"]])
    labels = np.asarray([CLASS_TO_INDEX[label] for label in frame["label"]])
    return images, labels


def train_keras(frames, kind: str, args) -> str:
    import tensorflow as tf
    from src.models import cnn

    tf.keras.utils.set_random_seed(args.seed)
    size = tuple(args.cnn_image_size if kind == "cnn" else args.image_size)
    x_train, y_train = load_arrays(frames["train"], size)
    x_val, y_val = load_arrays(frames["validation"], size)
    train_ds = cnn.make_dataset(x_train, y_train, args.batch_size, shuffle=True, seed=args.seed)
    val_ds = cnn.make_dataset(x_val, y_val, args.batch_size)
    class_weight = cnn.balanced_class_weights(y_train, len(CLASSES))
    destination = model_paths(MODELS_DIR)[kind]
    checkpoint = destination.with_name(destination.stem + "_checkpoint.keras")
    histories = []
    start = time.time()

    if kind == "cnn":
        model = cnn.build_cnn(size, len(CLASSES))
        histories.append(model.fit(
            train_ds, validation_data=val_ds, epochs=args.cnn_epochs,
            class_weight=class_weight, verbose=2,
            callbacks=cnn.default_callbacks(checkpoint, patience=15, reduce_lr_patience=5),
        ))
        metadata_extra = {"architecture": "baseline CNN from scratch"}
    else:
        model, base = cnn.build_transfer_model(len(CLASSES), size, backbone=args.backbone)
        log(f"Stage 1: training the classification head ({args.head_epochs} epochs max)")
        histories.append(model.fit(
            train_ds, validation_data=val_ds, epochs=args.head_epochs,
            class_weight=class_weight, verbose=2,
            callbacks=cnn.default_callbacks(checkpoint, patience=4, reduce_lr_patience=2),
        ))
        log(f"Stage 2: fine-tuning the top {args.unfreeze_layers or 'all'} backbone layers")
        cnn.unfreeze_backbone(model, base, args.unfreeze_layers or None, args.finetune_lr)
        histories.append(model.fit(
            train_ds, validation_data=val_ds, epochs=args.finetune_epochs,
            class_weight=class_weight, verbose=2,
            callbacks=cnn.default_callbacks(checkpoint, patience=6, reduce_lr_patience=2),
        ))
        metadata_extra = {"architecture": f"{args.backbone} (ImageNet) transfer learning",
                          "unfrozen_layers": args.unfreeze_layers or "all"}
    log(f"Trained {kind} in {(time.time() - start) / 60:.1f} min")

    merged = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    plot_training_history(type("History", (), {"history": merged})(),
                          FIGURES_DIR / f"{kind}_learning_curves.png")

    metadata = {"classes": CLASSES, "image_size": list(size), "input_range": "0-255",
                "seed": args.seed, **metadata_extra}
    cnn.save_model(model, destination, metadata)
    checkpoint.unlink(missing_ok=True)
    predictions = np.argmax(model.predict(x_val.astype(np.float32), verbose=0), axis=1)
    row = summarize(kind, [CLASSES[i] for i in y_val], [CLASSES[i] for i in predictions],
                    "validation")
    log(f"{DISPLAY_NAMES[kind]}: validation acc {row['Accuracy']:.4f}, "
        f"macro-F1 {row['Macro-F1']:.4f}")
    return kind


# --------------------------------------------------------------------------- #
# Held-out test evaluation
# --------------------------------------------------------------------------- #
def evaluate_test(frames, names) -> None:
    from src.inference.predict import load_inference_model, predict_probabilities

    frame = frames["test"]
    y_true = frame["label"].to_numpy()
    rows = []
    for name in names:
        path = model_paths(MODELS_DIR)[name]
        if not path.is_file():
            log(f"Skipped missing model: {path}")
            continue
        model = load_inference_model(name, MODELS_DIR)
        if name in MODEL_FEATURES:
            kind = MODEL_FEATURES[name]
            features = np.vstack([
                extract_features(load_image(p, TRADITIONAL_IMAGE_SIZE, "rgb"), kind)
                for p in frame["filepath"]
            ])
            y_pred = model.predict(features)
        else:
            from src.models.cnn import prepare_input
            size = tuple(model.waste_metadata["image_size"])
            images = np.stack([load_image(p, size, "rgb") for p in frame["filepath"]])
            probabilities = model.predict(prepare_input(images, model.waste_metadata), verbose=0)
            classes = model.waste_metadata.get("classes", CLASSES)
            y_pred = np.asarray([classes[i] for i in np.argmax(probabilities, axis=1)])
        row = summarize(name, y_true, y_pred, "test")
        report = row.pop("report")
        report.to_csv(REPORTS_DIR / "tables" / f"{name}_test_report.csv")
        rows.append(row)
        log(f"TEST {row['Model']:28s} acc {row['Accuracy']:.4f}  macro-F1 {row['Macro-F1']:.4f}")
    if rows:
        results = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False)
        results.to_csv(REPORTS_DIR / "results_summary.csv", index=False)
        log(f"Saved {REPORTS_DIR / 'results_summary.csv'}")
        log(results.to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["traditional", "transfer"],
                        choices=["traditional", "cnn", "transfer"])
    parser.add_argument(
        "--traditional-models",
        nargs="+",
        choices=[name for name, _, _ in TRADITIONAL_EXPERIMENTS],
        help="Train only these traditional classifiers; defaults to all four.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--backbone", default="efficientnetv2b0")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--cnn-image-size", type=int, nargs=2, default=[128, 128])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--finetune-lr", type=float, default=3e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=0,
                        help="Top backbone layers to fine-tune; 0 means all.")
    parser.add_argument("--cnn-epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate saved models on the held-out test split (do this once).")
    parser.add_argument("--skip-training", action="store_true",
                        help="Only run --evaluate-test on already saved models.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = load_frames(args.dataset_root)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    names = []
    for kind in args.models:
        if kind == "traditional":
            traditional_names = args.traditional_models or [
                n for n, _, _ in TRADITIONAL_EXPERIMENTS
            ]
            names.extend(train_traditional(frames, traditional_names) if not args.skip_training
                         else traditional_names)
        else:
            names.append(train_keras(frames, kind, args) if not args.skip_training else kind)
    if args.evaluate_test:
        evaluate_test(frames, names)


if __name__ == "__main__":
    main()
