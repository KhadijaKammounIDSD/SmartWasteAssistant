"""Fine-tune a YOLO detector on the prepared TACO dataset.

Run from the project root after ``python scripts/prepare_taco.py``::

    python scripts/train_yolo.py                       # yolo11s, imgsz 1024, 150 epochs
    python scripts/train_yolo.py --batch 4             # if the GPU runs out of memory
    python scripts/train_yolo.py --evaluate-test       # also score the held-out test split once

Why these defaults differ from the original 20-epoch YOLOv8n / 640 px run:

* TACO photos are large (up to ~4000 px) and many objects (cigarettes, bottle
  caps, pop tabs) are tiny. At 640 px they shrink to a few pixels. 1024 px keeps
  them detectable.
* YOLOv8n is the smallest model; the "s" size has ~3x the capacity and still
  fits a 6 GB laptop GPU at batch 8 with mixed precision.
* ~1,000 training images with 28 long-tailed classes need far more than 20
  epochs; early stopping (``--patience``) ends training when validation mAP
  stops improving, and ``best.pt`` is selected on validation.
* Windows starts each dataloader worker as a separate process that loads the
  CUDA libraries; 8 workers exhausted the paging file in the original run.

After training, the confidence threshold that maximizes mean F1 on the
*validation* split is saved to ``models/yolo/inference.json`` and used by the
app. The test split is evaluated only with ``--evaluate-test``.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.yolo import INFERENCE_CONFIG_NAME, ensure_ultralytics_font  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "detection" / "data.yaml")
    parser.add_argument("--model", default="yolo11s.pt",
                        help="Pretrained weights, e.g. yolo11s.pt, yolov8s.pt, yolo11m.pt.")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch", type=float, default=8,
                        help="Batch size, or a fraction in (0, 1) of GPU memory for AutoBatch.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0", help="CUDA device index, or 'cpu'.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    parser.add_argument("--name", default=None, help="Run name under runs/detect/.")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate best.pt on the held-out test split (do this once).")
    parser.add_argument("--skip-training", action="store_true",
                        help="Only tune the threshold / evaluate an existing run (--name).")
    return parser.parse_args()


def best_f1_threshold(metrics) -> tuple[float, float]:
    """Confidence that maximizes the class-mean F1 curve, as Ultralytics reports it."""
    box = metrics.box
    f1_curve = np.asarray(box.f1_curve)
    confidences = np.asarray(box.px)
    if f1_curve.size == 0:
        return 0.25, 0.0
    mean_f1 = f1_curve.mean(0)
    kernel = max(1, round(len(mean_f1) * 0.05))
    smoothed = np.convolve(mean_f1, np.ones(kernel) / kernel, mode="same")
    index = int(smoothed.argmax())
    return float(confidences[index]), float(mean_f1[index])


def per_class_table(metrics):
    import pandas as pd

    box = metrics.box
    rows = []
    for position, class_index in enumerate(box.ap_class_index):
        rows.append({
            "class": metrics.names[int(class_index)],
            "precision": float(box.p[position]),
            "recall": float(box.r[position]),
            "AP50": float(box.ap50[position]),
            "AP50-95": float(box.ap[position]),
        })
    return pd.DataFrame(rows).sort_values("AP50", ascending=False)


def summary(metrics) -> dict[str, float]:
    box = metrics.box
    return {"mAP50": float(box.map50), "mAP50-95": float(box.map),
            "precision": float(box.mp), "recall": float(box.mr)}


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Missing {args.data}. Run `python scripts/prepare_taco.py` first.")
    ensure_ultralytics_font(PROJECT_ROOT)
    from ultralytics import YOLO

    device = args.device if args.device == "cpu" else int(args.device)
    if device != "cpu":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is not available to this Python. Install CUDA-enabled PyTorch "
                "(see README) or pass --device cpu (very slow)."
            )
    batch = int(args.batch) if args.batch >= 1 else args.batch
    name = args.name or f"taco_{Path(args.model).stem}_{args.imgsz}"
    run_dir = PROJECT_ROOT / "runs" / "detect" / name

    if not args.skip_training:
        model = YOLO(args.model)
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch,
            workers=args.workers,
            device=device,
            seed=args.seed,
            deterministic=False,
            cache=False if args.cache == "none" else args.cache,
            project=str(run_dir.parent),
            name=name,
            exist_ok=True,
            cos_lr=True,
            close_mosaic=15,
            # Litter is photographed from above, so vertical flips are realistic.
            flipud=0.5,
            fliplr=0.5,
            mixup=0.1,
            scale=0.5,
            plots=True,
        )

    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise SystemExit(f"Training did not produce {best_weights}")
    detector = YOLO(str(best_weights))

    # Tune the display threshold on validation (never on test).
    val_metrics = detector.val(data=str(args.data), split="val", imgsz=args.imgsz,
                               batch=8,
                               device=device, conf=0.001, plots=True,
                               project=str(run_dir), name="val_best", exist_ok=True)
    threshold, f1 = best_f1_threshold(val_metrics)
    tables = PROJECT_ROOT / "reports" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    per_class_table(val_metrics).to_csv(tables / "yolo_val_per_class.csv", index=False)
    print("Validation:", summary(val_metrics))
    print(f"Best mean-F1 confidence threshold on validation: {threshold:.3f} (F1 {f1:.3f})")

    destination_dir = PROJECT_ROOT / "models" / "yolo"
    destination_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, destination_dir / "best.pt")
    config = {
        "weights": "best.pt",
        "source_run": str(run_dir.relative_to(PROJECT_ROOT)),
        "base_model": args.model,
        "imgsz": args.imgsz,
        "conf": round(threshold, 4),
        "iou": 0.6,
        "validation": summary(val_metrics),
        "classes": [detector.names[i] for i in sorted(detector.names)],
    }

    if args.evaluate_test:
        test_metrics = detector.val(data=str(args.data), split="test", imgsz=args.imgsz,
                                    device=device, conf=0.001, plots=True,
                                    project=str(run_dir), name="test_best", exist_ok=True)
        per_class_table(test_metrics).to_csv(tables / "yolo_test_per_class.csv", index=False)
        config["test"] = summary(test_metrics)
        print("Held-out test:", config["test"])

    (destination_dir / INFERENCE_CONFIG_NAME).write_text(json.dumps(config, indent=2),
                                                        encoding="utf-8")
    print(f"Copied {best_weights} -> {destination_dir / 'best.pt'}")
    print(f"Inference settings: {destination_dir / INFERENCE_CONFIG_NAME}")


if __name__ == "__main__":
    main()
