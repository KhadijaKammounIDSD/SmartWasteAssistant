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

Choose **HOG + SVM**, **HSV histogram + KNN**, **LBP + Random Forest**, or
**CNN** in the Streamlit app to classify an uploaded image. The saved CNN model
is `models\cnn\waste_cnn.keras`; the classical model files are under
`models\traditional\`.

The classification experiments and training workflow are documented in
`notebooks\00_dataset_exploration.ipynb` through
`notebooks\06_model_comparison.ipynb`. These models predict one label for the
entire image; they do not return object locations.

## 2. Object detection with TACO and YOLOv8

TACO is used for **object detection** in real-world litter scenes. Its COCO
bounding boxes are converted into YOLO format using the dataset's 28 official
supercategories. These labels differ from the six TrashNet classes, so TACO
detection and TrashNet classification are separate tasks and datasets.

After training, choose **YOLOv8 TACO object detector** in the Streamlit app. It
loads `models\yolo\best.pt` and displays each detected TACO category, confidence
score, and bounding box. The trained detector weights are not included in this
repository.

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
