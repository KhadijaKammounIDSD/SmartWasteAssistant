# Smart Waste Sorting Assistant

This project offers two separate waste-vision workflows:

1. **Image classification with TrashNet** — assigns one category to a whole image.
2. **Object detection with TACO and YOLOv8** — locates litter objects in a scene
   and predicts their TACO category.

## Setup

Use Python 3.10 or later, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the Streamlit app from the project root:

```powershell
streamlit run app\app.py
```

The app offers both TrashNet classification and TACO object detection. The
classifier weights are in `models\`; the YOLO detector weights are created by
following the detection instructions below.

## 1. Image classification with TrashNet

TrashNet is used for **whole-image classification** into six categories:
`cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`. The fixed split
manifests are in `data\splits\`:

- `train.csv` is used to fit model weights.
- `validation.csv` is used for model selection.
- `test.csv` is held out for final evaluation.

In the Streamlit app, choose **HOG + SVM**, **HSV histogram + KNN**,
**LBP + Random Forest**, or **CNN** to classify a TrashNet test image or an
uploaded image. The test selector reads the held-out images and labels from
`data\splits\test.csv`; the dataset files must exist at the manifest paths.
The app compares a test prediction with its ground-truth label. Use validation
data—not repeated experimentation on the held-out test set—to choose models.
The saved CNN model is `models\cnn\waste_cnn.keras`; the classical model files
are under `models\traditional\`.

The classification experiments and training workflow are documented in
`notebooks\00_dataset_exploration.ipynb` through
`notebooks\06_model_comparison.ipynb`. These models predict one label for the
entire image; they do not return object locations.

### Improving classification performance

The recorded TrashNet test results are a baseline, not a guarantee for photos
from a different camera or setting:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| HSV histogram + KNN | 69.7% | 68.1% |
| HOG + SVM | 61.6% | 60.2% |
| LBP + Random Forest | 59.7% | 56.7% |
| CNN trained from scratch | 53.7% | 45.3% |

Prioritize these steps before changing the final test set or reporting an
improvement:

1. Use the existing validation split to inspect per-class precision, recall,
   F1, and confusion matrices. The TrashNet test split is imbalanced (for
   example, 21 `trash` images versus 89 `paper` images), so macro-F1 and
   per-class recall matter in addition to accuracy.
2. Compare the small CNN trained from scratch with transfer learning from a
   pretrained image backbone. Tune unfreezing, learning rate, and regularization
   on validation data. Check class ordering and preprocessing carefully when
   loading or exporting weights.
3. Try class-weighted loss or balanced sampling, plus realistic training-only
   augmentation for lighting, crop, scale, and background variation. Avoid
   transformations that change material identity or create unrealistic images.
4. Treat the hand-crafted models as baselines. HSV histograms discard layout
   and can mistake backgrounds for material; HOG and LBP also have limited
   semantic understanding. Compare alternatives on the same fixed validation
   split rather than assuming one descriptor can generalize to arbitrary photos.
5. To measure performance on genuinely unseen photos, collect and label a
   separate, representative set from the cameras, backgrounds, object sizes,
   lighting, and scenes where the app will be used. Keep it separate from
   training and validation; evaluate it once after model selection. TrashNet
   contains mostly isolated material examples and cannot by itself establish
   performance on cluttered scenes.

### Improving YOLO detection

The recorded 20-epoch YOLOv8n TACO run reaches validation mAP50 of about 15.2%
and mAP50-95 of about 11.8% at its final epoch. This is a weak detection
baseline; these are validation metrics, not a measurement of arbitrary
uploaded-photo performance. Prioritize checking annotated boxes, class
frequency, and small or crowded objects; review false positives and missed
objects on validation examples. Then compare a larger pretrained detector,
training duration, image size, and augmentation using validation mAP and
per-class results. Tune inference confidence and other thresholds on validation
data as a precision/recall trade-off, not by guessing or tuning against test
images. For uploaded scenes outside TACO's distribution, collect and label
representative scenes and include them in a proper train/validation workflow.
The TACO 28-class taxonomy is different from the six TrashNet material classes,
so detector predictions are not directly interchangeable with classifier
labels.

## 2. Object detection with TACO and YOLOv8

TACO is used for **object detection** in real-world litter scenes. Its COCO
bounding boxes are converted into YOLO format using the dataset's 28 official
supercategories. These labels differ from the six TrashNet classes, so TACO
detection and TrashNet classification are separate tasks and datasets.

After training, choose **YOLOv8 TACO object detector** in the Streamlit app.
Its test-image selector reads from `detection\images\test\`; uploads are also
supported. It loads `models\yolo\best.pt` and displays each detected TACO
category, confidence score, and bounding box. The trained detector weights are
not included in this repository.

### Prepare the TACO dataset

From the project root, run:

```powershell
python scripts\prepare_taco.py
```

This downloads TACO's official `annotations.json` and source images into
`data\raw\taco\`, then creates `detection\images\`, `detection\labels\`, and a
local `detection\data.yaml`. Images are split deterministically into 70% train,
15% validation, and 15% test using seed 42. Failed image downloads are listed
in `detection\taco_download_failures.txt`. To retry failed downloads and rebuild
the prepared dataset, pass `--force`; this replaces only `detection\images\`
and `detection\labels\`.

TACO images have image-specific source and license terms. Review
`detection\taco_image_sources.csv` and the original source terms before
redistributing or using the images outside permitted research or educational
contexts. Dataset images, generated labels, and downloaded annotations are
excluded from version control.

### Train and evaluate YOLO

Open `notebooks\07_yolo_detection.ipynb` from the project root after preparing
TACO. The notebook uses COCO-pretrained `yolov8n.pt`, then fine-tunes on TACO
with 20 epochs, image size 640, batch size 8, and seed 42. If GPU memory is
insufficient, reduce the batch to 4. If Colab is too slow, reducing to 10
epochs is an option; record that deviation when reporting results.
The notebook prepares a local Matplotlib font fallback for Ultralytics so its
dataset checks and plots do not need to fetch `Arial.ttf` from the network.

For local NVIDIA GPU training on Windows, activate the project's `.venv` and
install CUDA-enabled PyTorch in that same environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

Restart the notebook kernel after installation and select `.venv`. The training
cell explicitly selects GPU 0 and stops with an error if CUDA is unavailable.
The CUDA-enabled PyTorch wheels include the runtime; a separate CUDA Toolkit
installation is generally not needed. Use a compatible, up-to-date NVIDIA
driver.

The notebook reviews training curves, evaluates `best.pt` on the held-out test
split, and compares pretrained COCO with fine-tuned YOLO on up to three test
images that contain at least two annotated objects. Because COCO and TACO
taxonomies differ, that comparison only includes exact class-name matches.

The detector predicts TACO supercategories (for example `Bottle`, `Can`,
`Carton`, or `Plastic bag & wrapper`), not the six TrashNet material labels.
TACO is long-tailed: some supercategories have very few examples, so per-class
performance will vary. Use validation for model selection; do not tune against
test results. Report the actual training configuration and metrics.

## Project resources

- `notebooks\00_dataset_exploration.ipynb`–`06_model_comparison.ipynb`:
  TrashNet classification workflow.
- `notebooks\07_yolo_detection.ipynb`: YOLO inference, fine-tuning, evaluation,
  and before/after comparison on TACO.
- `scripts\prepare_taco.py`: TACO download and COCO-to-YOLO dataset preparation.
- `src\inference\`: shared model loading and prediction helpers.
- `app\app.py`: Streamlit interface for classification and detection.
