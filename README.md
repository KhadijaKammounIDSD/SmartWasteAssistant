# Smart Waste Sorting Assistant

This project classifies a whole image into one of six TrashNet categories
(`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) using classical
machine-learning models or a CNN. It also provides an optional YOLOv8 object
detector for images containing one or more individually annotated waste items.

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

The existing classifier weights are stored under `models\`. Select one of the
traditional models or the CNN for whole-image classification.

## YOLO object detection

Choose **YOLOv8 waste detector** in the app to locate and classify each object.
The app loads `models\yolo\best.pt` and displays each detected class, confidence
score, and bounding box. The weights are not included in this repository; train
them with `notebooks\07_yolo_detection.ipynb` and copy the resulting
`best.pt` into `models\yolo\best.pt`.

YOLO needs bounding-box annotations. The current `data\splits\*.csv` files
contain one image-level category per image and cannot train an object detector.
Do not treat those image labels as boxes or expect an un-fine-tuned COCO model to
recognize the six TrashNet categories. Prepare and annotate a YOLO dataset first:

```text
detection\
  data.yaml
  images\
    train\
    val\
    test\
  labels\
    train\
    val\
    test\
```

Each image must have a matching text file under the corresponding `labels`
split. Each non-empty line uses YOLO format:
`class_id x_center y_center width height`, with coordinates normalized to
`[0, 1]`. Empty label files are valid for images with no target objects. Keep
class IDs in the same order as the `names` list in `detection\data.yaml`; for
this project the suggested order is the six TrashNet categories above.

`data.yaml` must define `path`, `train`, `val`, `test`, and `names`, for example:

```yaml
path: .
train: images/train
val: images/val
test: images/test
names:
  0: cardboard
  1: glass
  2: metal
  3: paper
  4: plastic
  5: trash
```

Run the notebook from the project root after preparing the dataset. Its starting
configuration is 20 epochs, image size 640, batch size 16, and seed 42. If GPU
memory is insufficient, reduce the batch to 8 and then 4. For a slow Colab
session, reducing to 10 epochs is an option; record that change when reporting
results. The notebook saves training plots/metrics and evaluates `best.pt` on
the untouched `test` split. It also compares COCO and fine-tuned detections at
confidence 0.25 for the first three test images with at least two annotated
objects, using only class names shared by both models.

YOLO metrics are meaningful only when the images have accurate box annotations.
Report the actual training configuration and interpret test scores only after
the model and thresholds are finalized on the validation split.

## Project resources

- `notebooks\00_dataset_exploration.ipynb`–`06_model_comparison.ipynb`:
  classification workflow.
- `notebooks\07_yolo_detection.ipynb`: YOLO inference, fine-tuning, evaluation,
  and before/after comparison.
- `src\inference\`: shared model loading and prediction helpers.
- `app\app.py`: Streamlit interface for classification and detection.
