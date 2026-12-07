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

### Training the classifiers

The split manifests contain absolute paths from the machine that created them.
`read_split` remaps them automatically to `data\raw\trashnet\<class>\<file>`,
the kagglehub cache, or the folder named by the `TRASHNET_ROOT` environment
variable; split membership never changes.

```powershell
# Model selection on the validation split only:
python scripts\train_classifiers.py --models traditional cnn transfer
# Train only one traditional classifier without overwriting the others:
python scripts\train_classifiers.py --models traditional --traditional-models combined_svm
# Once all choices are final, score the held-out test split a single time:
python scripts\train_classifiers.py --models traditional cnn transfer --skip-training --evaluate-test
```

The same steps are in notebooks 04 (classical), 05 (CNNs) and 06 (test comparison).
Test results are written to `reports\results_summary.csv`, with per-class reports in
`reports\tables\` and confusion matrices in `reports\figures\`.

### Baseline results and what changed

Original test results (before the changes below):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| HSV histogram + KNN | 69.7% | 68.1% |
| HOG + SVM | 61.6% | 60.2% |
| LBP + Random Forest | 59.7% | 56.7% |
| CNN trained from scratch | 53.7% | 45.3% |

Causes found and fixed:

1. **`src/models/` was never committed.** `.gitignore` listed `models/`, which also
   matched `src/models/`, so the notebooks and app could not import their model
   code on a fresh clone. The pattern is now `/models/` and the modules were
   restored in `src/models/traditional.py` and `src/models/cnn.py`.
2. **The CNN had no real augmentation.** The augmentation layers were applied once
   to the whole training array before `fit`, so every epoch saw the same images.
   Augmentation is now a layer inside the model, re-sampled for every batch and
   disabled automatically at inference.
3. **No transfer learning.** A small CNN cannot learn good features from ~1,800
   images. The new `transfer` model fine-tunes an ImageNet-pretrained
   EfficientNetV2-B0 at 224 x 224 in two stages (head, then backbone with a small
   learning rate). This is the model to use; pretrained CNNs typically reach
   roughly 90% accuracy on TrashNet, far above hand-crafted features. Measure it
   yourself on validation and test.
4. **Unscaled, unbalanced classical models.** Pipelines now include
   `StandardScaler`, balanced class weights (`trash` is ~5% of images), and a small
   validation grid. A combined HSV + HOG + LBP + SVM model was added.
5. **Class imbalance in the CNNs.** Training uses inverse-frequency class weights.
6. **Preprocessing mismatch risk.** Keras models take raw `[0, 255]` pixels and do
   their own rescaling; a `.json` sidecar stores class order, input size and pixel
   range, and the app reads it. Older models without a sidecar still load with
   the legacy `[0, 1]` scaling.
7. **Rotated uploads.** Phone photos were analysed sideways because the EXIF
   orientation was ignored; the app now applies it.

TrashNet contains isolated objects on plain backgrounds. To measure performance on
your own photos, label a separate, representative set and evaluate it once after
model selection.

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
# Recommended: merge the long tail into "Other" (10 classes)
python scripts\prepare_taco.py --force --taxonomy top-k --top-k 10
```

This downloads TACO's official `annotations.json` and source images into
`data\raw\taco\`, then creates `detection\images\`, `detection\labels\`, and a
local `detection\data.yaml`. Images are split deterministically into 70% train,
15% validation, and 15% test using seed 42. Exported images are upright (EXIF
orientation applied, so every loader sees the frame the boxes were drawn on) and
downscaled to at most 1600 px (`--max-side`), which keeps small litter visible
while making training much faster. Per-class box counts are written to
`detection\class_counts.csv`. Failed image downloads are listed in
`detection\taco_download_failures.txt`. `--force` replaces only
`detection\images\` and `detection\labels\`.

With the default `--taxonomy supercategory`, the detector predicts TACO's 28
supercategories; many have fewer than 30 training boxes and cannot be learned
reliably from ~1,000 images. `--taxonomy top-k` keeps the most frequent classes
in the training split and merges the rest (and `Unlabeled litter`) into `Other`.
Its mAP is not directly comparable with the 28-class mAP because the task is
different; report which taxonomy you used.

TACO images have image-specific source and license terms. Review
`detection\taco_image_sources.csv` and the original source terms before
redistributing or using the images outside permitted research or educational
contexts. Dataset images, generated labels, and downloaded annotations are
excluded from version control.

### Train and evaluate YOLO

```powershell
python scripts\train_yolo.py                 # yolo11s.pt, imgsz 1024, up to 150 epochs
python scripts\train_yolo.py --batch 4       # if the GPU runs out of memory
python scripts\train_yolo.py --skip-training --name <run name> --evaluate-test   # test once, at the end
```

The original run (YOLOv8n, 640 px, 20 epochs) reached validation mAP50 of about
15%. Causes and changes:

- **Too small an input size.** TACO photos are up to ~4000 px; at 640 px
  cigarettes, caps and pop tabs shrink to a few pixels. Default is now 1024.
- **Smallest model, far too few epochs.** Default is `yolo11s.pt`, up to 150
  epochs with early stopping (`--patience 40`) on validation mAP, cosine LR,
  vertical flips (litter is photographed from above) and light mixup.
- **Windows crash.** 8 dataloader workers exhausted the paging file
  (`WinError 1455`); the default is now 2 (`--workers`).
- **Untuned threshold.** The app used a fixed 0.25 confidence while validation
  recall was ~17%. The script now picks the confidence that maximizes mean F1 on
  the validation split and saves it, with the training image size, in
  `models\yolo\inference.json`; the app uses it as the default of a slider.
- **Long-tailed classes.** See `--taxonomy top-k` above. Per-class validation AP
  is saved to `reports\tables\yolo_val_per_class.csv`.

Notebook `07_yolo_detection.ipynb` runs the same script and then shows training
curves, the test evaluation, and before/after examples.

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
