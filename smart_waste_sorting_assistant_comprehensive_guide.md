# Smart Waste Sorting Assistant
## Comprehensive Project Guide: Architecture, Pipeline, Environment Setup, and Notebooks

**Project type:** Computer Vision — classical image processing, traditional machine learning, and deep learning  
**Primary dataset:** [TrashNet](https://github.com/garythung/trashnet)  
**Main output:** An application that accepts an image of a waste item and predicts one of six classes.

---

## 1. Project overview

### 1.1 Problem and objective

This project develops a **Smart Waste Sorting Assistant** that classifies an uploaded image into one of six categories: cardboard, glass, metal, paper, plastic, or trash. It compares three computer-vision approaches:

- **Classical computer vision:** image transformations and processing operations.
- **Traditional machine learning:** handcrafted visual descriptors followed by supervised classifiers.
- **Deep learning:** a convolutional neural network (CNN) that learns visual features from images.

The goal is a manageable educational prototype, not an industrial recycling system.

### 1.2 Expected application behavior

1. The user uploads an image.
2. The application displays the image.
3. The user selects a trained model (or uses the default model).
4. The application predicts one of the six classes.
5. The application displays the predicted class and a model confidence/score.
6. Optionally, it displays predictions from multiple models for comparison.

The application predicts a visual category. It does not guarantee the exact material composition, contamination status, or local recyclability rules.

**Scope boundary:** The core task is whole-image classification. Do not describe the output as object detection or segmentation unless those tasks are separately implemented and evaluated. TrashNet does not provide the bounding boxes or pixel masks required to evaluate those tasks.

### 1.3 Dataset

Use [TrashNet](https://github.com/garythung/trashnet) as the primary dataset. Its six categories are `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.

Inspect the downloaded directory and count images per class rather than assuming that every copy is complete or balanced. TrashNet is relatively small and many images have simple backgrounds, so performance may not generalize to cluttered real-world scenes. If time permits, collect a small separate set of real-world images for a qualitative external test. Keep it separate from training, validation, and the main test set, and report it independently.

---

## 2. Overall pipeline

```text
TrashNet dataset
      |
      v
Dataset inspection and class analysis
      |
      v
Fixed train / validation / test split
      |
      +--------------------------------------+
      |                                      |
      v                                      v
Classical image processing              Image preparation
      |                                      |
      v                                      +----------------------+
Visual examples and analysis              |                      |
                                             v                      v
                                   Handcrafted features       CNN tensors
                                   HOG / LBP / color              |
                                             |                    v
                                             v                CNN training
                                   KNN / SVM / Random Forest       |
                                             |                    |
                                             +----------+---------+
                                                        |
                                                        v
                                         Compare on the same test set
                                                        |
                                                        v
                                         Save selected models
                                                        |
                                                        v
                                         Streamlit demonstration app
```

The classical-processing branch is primarily a visual and methodological study. Do not force every classical operation into the classifier. The traditional-ML and CNN branches are the main classification approaches to compare.

| Approach | Image representation | Classifier / output |
|---|---|---|
| Classical CV | Processed images and transformations | Visual demonstration and qualitative analysis |
| Color + KNN | RGB or HSV color histogram | K-Nearest Neighbors |
| HOG + SVM | Histogram of Oriented Gradients | Support Vector Machine |
| LBP + Random Forest | Local Binary Pattern histogram | Random Forest |
| CNN | Resized image tensor | Convolutional Neural Network |

If time is limited, prioritize HOG + SVM and HSV histogram + KNN for traditional ML. Add LBP + Random Forest as an extra experiment.

---

## 3. Tools and technologies

| Purpose | Recommended tool |
|---|---|
| Language | Python 3 |
| Development | JupyterLab or VS Code |
| Numerical operations | NumPy |
| Data handling | pandas |
| Image loading and processing | OpenCV (`opencv-python`) |
| Classical image processing | scikit-image |
| Traditional ML | scikit-learn |
| Deep learning | TensorFlow/Keras |
| Visualization | Matplotlib, Seaborn |
| Demo | Streamlit |
| Model persistence | joblib (traditional ML), Keras model saving (CNN) |
| Version control | Git |

Use one deep-learning framework consistently. This guide uses TensorFlow/Keras. If your team has standardized on PyTorch, adapt the CNN implementation rather than maintaining two frameworks.

A CPU is sufficient for exploration, classical CV, and small traditional-ML experiments. CNN training can run on CPU but may take longer. Verify GPU availability from the installed framework before relying on it; installing CUDA alone does not guarantee framework GPU support.

---

## 4. Repository architecture

```text
smart-waste-sorting-assistant/
│
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   └── trashnet/
│   │       ├── cardboard/
│   │       ├── glass/
│   │       ├── metal/
│   │       ├── paper/
│   │       ├── plastic/
│   │       └── trash/
│   ├── processed/
│   │   ├── classical_examples/
│   │   └── external_test/       # optional; keep separate
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── notebooks/
│   ├── 00_dataset_exploration.ipynb
│   ├── 01_data_preparation.ipynb
│   ├── 02_classical_vision.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_traditional_ml.ipynb
│   ├── 05_cnn_classification.ipynb
│   └── 06_model_comparison.ipynb
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   └── split_data.py
│   ├── classical/
│   │   └── preprocessing.py
│   ├── features/
│   │   └── descriptors.py
│   ├── models/
│   │   ├── traditional.py
│   │   └── cnn.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── inference/
│       └── predict.py
│
├── models/
│   ├── traditional/
│   │   ├── hog_svm.joblib
│   │   ├── hsv_knn.joblib
│   │   └── lbp_rf.joblib
│   └── cnn/
│       └── waste_cnn.keras
│
├── reports/
│   ├── figures/
│   ├── tables/
│   └── results_summary.csv
│
└── app/
    ├── app.py
    └── utils.py
```

### 4.1 Folder responsibilities

- `data/raw/`: original downloaded data; do not modify source images.
- `data/processed/`: derived images and optional external test images.
- `data/splits/`: CSV manifests containing image paths, labels, and split membership.
- `notebooks/`: ordered experiments, plots, results, and explanations.
- `src/`: reusable functions imported by notebooks and the app.
- `models/`: trained model artifacts required for inference.
- `reports/`: final plots, tables, and exported metrics.
- `app/`: Streamlit interface.
- `config/`: shared settings such as image dimensions, random seed, and class order.

Do not commit the complete dataset or large model artifacts to Git unless repository limits and course requirements allow it. Document how to obtain the data and reproduce the models.

---

## 5. Environment setup: from an empty folder

### Step 1 — Install prerequisites

Install Python 3.10 or 3.11 (choose a version supported by the TensorFlow release you install), Git, and VS Code or JupyterLab.

```bash
python --version
git --version
```

Use `python3` instead of `python` on systems where that is the Python 3 command.

### Step 2 — Create the project and initialize Git

```bash
mkdir smart-waste-sorting-assistant
cd smart-waste-sorting-assistant
git init
```

Create the directories shown in the repository architecture.

### Step 3 — Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

### Step 4 — Create `requirements.txt`

Starting package list:

```text
numpy
pandas
matplotlib
seaborn
opencv-python
scikit-image
scikit-learn
joblib
jupyterlab
ipykernel
tensorflow
streamlit
Pillow
PyYAML
```

Install packages:

```bash
pip install -r requirements.txt
```

For reproducibility, record the versions that work in your environment:

```bash
pip freeze > requirements-lock.txt
```

Do not copy a lock file blindly from another machine. TensorFlow compatibility depends on Python and operating-system versions. If installation fails, consult the framework's official installation instructions and select a compatible Python version.

### Step 5 — Register the notebook kernel

```bash
python -m ipykernel install --user --name waste-sorting --display-name "Python (waste-sorting)"
jupyter lab
```

Select the `Python (waste-sorting)` kernel in the notebooks.

### Step 6 — Download and place TrashNet

Download the dataset from https://github.com/garythung/trashnet and place the six class directories under:

```text
data/raw/trashnet/
```

If the archive contains an extra parent directory, move the six class folders into the expected location or update the dataset root in the configuration.

### Step 7 — Add shared configuration

Example `config/config.yaml`:

```yaml
project:
  name: smart-waste-sorting-assistant
  random_seed: 42

data:
  dataset_root: data/raw/trashnet
  split_dir: data/splits
  classes:
    - cardboard
    - glass
    - metal
    - paper
    - plastic
    - trash
  image_size: [128, 128]

training:
  test_size: 0.15
  validation_size: 0.15
  batch_size: 32
  epochs: 30

paths:
  models_dir: models
  reports_dir: reports
```

These are initial settings, not guaranteed optimal values. Keep the class order fixed and reuse it for label encoding, prediction display, and model loading.

### Step 8 — Add `.gitignore`

```gitignore
.venv/
__pycache__/
.ipynb_checkpoints/
.DS_Store

data/raw/
data/processed/
models/
reports/figures/*.png
reports/tables/*.csv

.env
```

Adjust this file to match the instructor's submission requirements. Do not ignore artifacts that must be submitted.

### Step 9 — Verify imports

```bash
python -c "import cv2, sklearn, skimage, tensorflow, streamlit; print('Environment OK')"
```

Then check TensorFlow:

```python
import tensorflow as tf
print(tf.__version__)
print(tf.config.list_physical_devices())
```

---

## 6. Data management and experimental rules

### 6.1 Fixed split

Create the split once and save it to CSV. A reasonable initial split is 70% training, 15% validation, and 15% testing. Use stratification by class and a fixed random seed. Inspect the resulting counts; small datasets can produce imperfect proportions.

- Training set: fit model parameters.
- Validation set: compare approaches and tune hyperparameters.
- Test set: final evaluation only.

### 6.2 Prevent data leakage

- Do not use the test set for feature selection, scaling, or hyperparameter tuning.
- Fit scalers and other learned preprocessing steps on training data only.
- Prefer a scikit-learn `Pipeline` so preprocessing and the classifier are fitted together.
- Check for duplicate or near-duplicate images across splits where practical.
- Do not tune repeatedly against test results.

### 6.3 Consistent preprocessing

- Use the same split files for all classification approaches.
- Keep a single class-to-index mapping.
- Document image dimensions and color-space conventions.
- Record all preprocessing and augmentation choices.
- Apply augmentation only to training data, never to validation or test data.

### 6.4 Confidence score

A `predict_proba` or softmax output is a model score. It is not automatically a calibrated probability that the prediction is correct. Label it **model confidence** or **prediction score** in the app.

---

# 7. Notebook plan — run in this order

Each notebook should begin with its objective and end with observations, limitations, and a short conclusion. Put reusable functions in `src/` instead of copying large blocks between notebooks.

## Notebook 00 — `00_dataset_exploration.ipynb`

**Objective:** Understand the dataset before preprocessing or training.

1. **Imports and paths:** import NumPy, pandas, Matplotlib, OpenCV, and `pathlib`; define and validate the dataset root.
2. **Discover the dataset:** list class directories; verify the six expected names; enumerate supported image files.
3. **Statistics:** count images per class; calculate the total; plot the class distribution; identify imbalance.
4. **Visual inspection:** display a random sample grid from each class; inspect dimensions and aspect ratios; identify unreadable files, duplicates, unusual backgrounds, and ambiguous labels.
5. **Observations:** note whether objects are centered, backgrounds are simple, and which classes appear visually similar.

**Expected outputs:** `reports/figures/class_distribution.png`, `reports/figures/dataset_samples.png`, and a written dataset summary.

**Done when:** all expected class folders are found and images can be loaded reliably.

## Notebook 01 — `01_data_preparation.ipynb`

**Objective:** Create a reproducible split and shared image-loading rules.

1. Build a DataFrame containing at least `filepath` and `label`.
2. Check for missing or unreadable images.
3. Create stratified train/validation/test splits using a fixed seed.
4. Save `train.csv`, `validation.csv`, and `test.csv` under `data/splits/`.
5. Print class counts for every split and verify that file paths do not overlap.
6. Implement reusable image loading in `src/data/dataset.py`.
7. Convert BGR to RGB when using OpenCV for display or RGB features.
8. Define a consistent resize function for CNN inputs and a grayscale function for HOG/LBP.
9. Optionally preview modest training augmentations (small rotations, flips, zoom, or brightness changes). Avoid transformations that change the class or remove important object content.

**Expected outputs:** three split CSV files and reusable loading functions.

**Done when:** all later notebooks use these exact split files.

## Notebook 02 — `02_classical_vision.ipynb`

**Objective:** Demonstrate classical image-processing operations and analyze their effects. This is primarily a visual study; do not claim that thresholding or morphology reliably segments every TrashNet image.

1. Select representative images from all six classes, including challenging examples.
2. **Color spaces:** display RGB, grayscale, and HSV versions; explain what each representation emphasizes.
3. **Filtering:** apply Gaussian blur and median filtering; compare noise reduction and edge preservation; note that filtering can remove useful details too.
4. **Thresholding:** try global thresholding and, where useful, adaptive thresholding; compare binary output with the original; explain failures when foreground and background intensities overlap.
5. **Morphology:** demonstrate erosion, dilation, opening, and closing; explain how they alter regions and boundaries.
6. **Contours:** find contours in thresholded examples and draw them on the original image; discuss background contours and false detections.
7. **Qualitative analysis:** compare classes and record the effect of color, shadows, background, and object shape.

**Expected outputs:** figures for color spaces, filtering, thresholding, and morphology/contours under `reports/figures/`.

**Done when:** each operation is explained and its effect and limitations are illustrated. A perfect foreground mask is not required.

## Notebook 03 — `03_feature_extraction.ipynb`

**Objective:** Extract handcrafted descriptors for traditional ML. The course material introduces HOG, LBP, and color histograms, associating shape/contours with HOG, texture with LBP, and dominant colors with histograms.

### A. Color histograms

1. Load an image and convert it to RGB or HSV.
2. Compute histograms for selected channels.
3. Normalize histograms so magnitudes are comparable.
4. Concatenate channel histograms into one vector.
5. Plot examples from different classes and compare RGB/HSV behavior.

**Limitation:** a histogram loses spatial arrangement; different objects may have similar color distributions.

### B. HOG — Histogram of Oriented Gradients

1. Convert to grayscale and resize consistently.
2. Extract HOG descriptors with scikit-image.
3. Visualize HOG.
4. Store the descriptor as a one-dimensional vector.
5. Verify that every image produces the same vector length.

HOG captures local gradient/shape information but does not directly encode color.

### C. LBP — Local Binary Patterns

1. Convert to grayscale.
2. Compute the LBP representation.
3. Calculate and normalize an LBP histogram.
4. Store the vector and visualize example patterns.

LBP describes local texture. It can be sensitive to noise and may be less useful for objects with weak texture.

### D. Build feature matrices

Create train, validation, and test feature matrices for each descriptor, with labels in exactly the same row order. Suggested names:

```python
X_train_hog, X_val_hog, X_test_hog
X_train_lbp, X_val_lbp, X_test_lbp
X_train_hsv, X_val_hsv, X_test_hsv
```

Fit any scaler on training features only. Save feature matrices only if it improves reproducibility or avoids expensive repeated extraction.

**Expected outputs:** descriptor visualizations, feature dimensions, and reusable functions in `src/features/descriptors.py`.

**Done when:** each image maps to a finite, fixed-length numeric vector for each descriptor.

## Notebook 04 — `04_traditional_ml.ipynb`

**Objective:** Train supervised classifiers on handcrafted features.

### Experiment 1 — HSV histogram + KNN

1. Load the saved split files and HSV features.
2. Train KNN.
3. Try a small range of `n_neighbors` values.
4. Optionally compare distance metrics.
5. Select settings using validation performance.
6. Save the fitted model or pipeline.

### Experiment 2 — HOG + SVM

1. Load HOG features.
2. Fit a scaler on training data only if scaling is used.
3. Train an SVM.
4. Compare a small number of kernels or `C` values.
5. Select settings using validation performance.
6. Save the complete fitted pipeline.

HOG + SVM is a suitable baseline and is also demonstrated in the course material for whole-image classification.

### Experiment 3 — LBP + Random Forest

1. Load LBP features.
2. Train a Random Forest.
3. Test a small number of tree-count and depth settings.
4. Select settings using validation performance.
5. Save the fitted model.

### Evaluation and persistence

During model selection, calculate accuracy, precision, recall, F1-score, and confusion matrix on validation data. Include macro-averaged metrics, especially if classes are imbalanced.

Example saving:

```python
import joblib
joblib.dump(model_pipeline, "models/traditional/hog_svm.joblib")
```

Save the complete fitted pipeline, including scaling where applicable, so inference repeats the same transformations.

**Expected outputs:** validation metrics, confusion matrices, saved artifacts, and a comparison table.

**Done when:** at least one traditional ML model is trained, evaluated, and saved; preferably complete all three experiments.

## Notebook 05 — `05_cnn_classification.ipynb`

**Objective:** Train a CNN to classify the six waste categories from images.

1. **Load fixed splits:** use the CSV files; load images and labels; resize consistently (for example, 128 × 128).
2. **Normalize:** scale pixel values consistently, for example from `[0, 255]` to `[0, 1]`.
3. **Augment training data only:** use modest flips, small rotations, or zoom; keep validation and test images unchanged.
4. **Build a baseline CNN:** convolution layers, ReLU activations, pooling, flattening or global pooling, dense layer(s), and a six-unit output layer.
5. **Compile:** choose an optimizer such as Adam, a multi-class loss appropriate to the label encoding, and accuracy as a metric.
6. **Train:** monitor validation loss and accuracy; use early stopping and model checkpointing where appropriate; record epochs and training time.
7. **Learning curves:** plot training/validation accuracy and loss; discuss overfitting or underfitting.
8. **Test evaluation:** load the best validation-selected checkpoint and evaluate once on the test set using the same metrics as traditional ML.
9. **Error analysis:** display misclassified images and investigate confusing class pairs, image quality, lighting, shape, texture, and background.
10. **Save:** store the best CNN under `models/cnn/` and preserve class order and preprocessing settings.

**Optional extension:** if the baseline CNN performs poorly and time permits, try transfer learning with a pretrained model such as MobileNetV2. Report it separately from the baseline; it is not required for the core scope.

**Expected outputs:** saved CNN, learning curves, test metrics, confusion matrix, and correct/incorrect prediction examples.

**Done when:** the CNN uses the fixed split and its inference preprocessing exactly matches training preprocessing.

## Notebook 06 — `06_model_comparison.ipynb`

**Objective:** Compare final models fairly and select one for the app.

1. Load the final selected traditional ML models and CNN.
2. Evaluate every model on the same untouched test set.
3. Calculate accuracy, macro precision, macro recall, macro-F1, per-class metrics, and confusion matrix.
4. Measure inference time with the same hardware and a documented procedure.
5. Create a comparison table and plots.
6. Review the most frequent class confusions.
7. Discuss model size, computation, strengths, and limitations.

| Model | Input/features | Accuracy | Macro precision | Macro recall | Macro-F1 | Inference time |
|---|---|---:|---:|---:|---:|---:|
| KNN | HSV histogram | — | — | — | — | — |
| SVM | HOG | — | — | — | — | — |
| Random Forest | LBP | — | — | — | — | — |
| CNN | Resized image | — | — | — | — | — |

Fill the table with measured results only. Never invent or estimate scores.

Interpretation questions:
- Which model has the best macro-F1?
- Which classes are most frequently confused?
- Do color features help some classes?
- Does HOG capture useful shape information?
- Does LBP help with textured materials?
- Does the CNN outperform handcrafted features?
- What are the computational trade-offs?
- How might dataset size and simple backgrounds affect generalization?

**Expected outputs:** `reports/results_summary.csv`, model-comparison figures, confusion matrices, and written interpretation.

**Done when:** all final models are evaluated on the same test images and class order.

---

## 8. Reusable source-code modules

Move repeated functions from notebooks into `src/` as the implementation stabilizes.

### `src/data/dataset.py`

- Read split CSV files.
- Load an image safely.
- Convert color formats consistently.
- Resize images.
- Return image and label data.

### `src/data/split_data.py`

- Discover image paths and labels.
- Create stratified splits.
- Check path overlap.
- Save split CSV files.

### `src/classical/preprocessing.py`

Suggested functions: `to_grayscale`, `to_hsv`, `apply_gaussian_blur`, `apply_median_filter`, `apply_threshold`, `apply_morphology`, and `find_and_draw_contours`.

### `src/features/descriptors.py`

Suggested functions: `extract_color_histogram`, `extract_hog`, and `extract_lbp_histogram`. Each should return a consistent one-dimensional numeric vector.

### `src/models/traditional.py`

Construct KNN, SVM, and Random Forest estimators; define small parameter grids; build scikit-learn pipelines; save and load fitted models.

### `src/models/cnn.py`

Build and compile the CNN; define callbacks; save and load the model.

### `src/evaluation/metrics.py`

Implement reusable evaluation, confusion-matrix plotting, and training-history plotting functions.

### `src/inference/predict.py`

Load a saved model, apply the exact expected preprocessing, generate a prediction, map the output index to a class name, and return the predicted class and model score.

---

## 9. Streamlit application

The app is the practical demonstration. It should load saved models; it must not train them every time the page opens.

### 9.1 Suggested interface

```text
--------------------------------------------------
          SMART WASTE SORTING ASSISTANT
--------------------------------------------------
Upload a waste image
[ Choose an image ]

[ Uploaded image preview ]

Choose model:
( ) HOG + SVM
( ) HSV + KNN
( ) LBP + Random Forest
( ) CNN

[ Classify ]

Predicted category: PLASTIC
Model confidence: 0.87

Note: This is an image-based prediction. It does not
establish local recycling rules or material composition.
--------------------------------------------------
```

The displayed score is an illustrative UI example, not a project result.

### 9.2 Implementation steps

1. Create `app/app.py`.
2. Import Streamlit, PIL, and the shared inference functions.
3. Add a file uploader restricted to supported image formats.
4. Display the uploaded image.
5. Load saved models once (use caching where appropriate).
6. Let the user choose a model.
7. Call the shared inference function.
8. Display the predicted class and model score.
9. Handle invalid files and model-loading errors.

Run from the project root:

```bash
streamlit run app/app.py
```

### 9.3 Training/inference consistency

The app must use the same color order (RGB/BGR), resize dimensions, normalization, descriptor parameters, fitted scaler/pipeline, and class-index mapping as the corresponding training process. A mismatch can invalidate predictions even when the model file is correct.

---

## 10. Evaluation protocol

### 10.1 Metrics

- **Accuracy:** fraction of all test images classified correctly.
- **Precision:** among images predicted as a class, the fraction that truly belongs to that class.
- **Recall:** among images belonging to a class, the fraction correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **Macro-F1:** unweighted average of the six class F1-scores.
- **Confusion matrix:** shows which true classes are predicted as which classes.

Macro-F1 is useful when class counts differ because it gives each class equal weight.

### 10.2 Error analysis

For each final model, show correct and incorrect predictions, identify common confusion pairs, inspect blur/lighting/visibility/background, and discuss dataset limitations.

### 10.3 Optional external test

If collecting real-world photos, do not use them for training or hyperparameter tuning. Record their labels, use the six classes only where genuinely applicable, report results separately from the TrashNet test set, and explain that a small hand-collected sample is not a representative benchmark.

---

## 11. Suggested team workflow

Agree on the data split, class order, preprocessing conventions, and evaluation protocol before dividing work.

| Workstream | Responsibilities | Deliverables |
|---|---|---|
| Dataset and preparation | Download, inspect, create split, data loader | Notebooks 00–01, split CSVs |
| Classical CV | Color spaces, filtering, thresholding, morphology, contours | Notebook 02, figures |
| Traditional ML | HOG/LBP/histograms and classifiers | Notebooks 03–04, saved models |
| Deep learning | CNN training, validation, error analysis | Notebook 05, saved CNN |
| Integration/evaluation | Common metrics, comparison, Streamlit app | Notebook 06, app, results |

These workstreams are not isolated. Everyone should review the final integration and understand the complete pipeline.

---

## 12. Suggested milestones and checklist

### Milestone 1 — Setup
- [ ] Create repository and folders.
- [ ] Configure virtual environment.
- [ ] Install and verify dependencies.
- [ ] Download TrashNet.
- [ ] Confirm six class folders are readable.

### Milestone 2 — Data
- [ ] Complete Notebook 00.
- [ ] Inspect class distribution and sample images.
- [ ] Complete Notebook 01.
- [ ] Save fixed split CSVs.
- [ ] Verify no split overlap.

### Milestone 3 — Classical CV
- [ ] Complete Notebook 02.
- [ ] Demonstrate color spaces and filtering.
- [ ] Demonstrate thresholding, morphology, and contours.
- [ ] Document limitations.

### Milestone 4 — Traditional ML
- [ ] Complete Notebook 03.
- [ ] Extract color histograms, HOG, and LBP.
- [ ] Complete Notebook 04.
- [ ] Train at least one classifier.
- [ ] Save its fitted pipeline/model.

### Milestone 5 — Deep learning
- [ ] Complete Notebook 05.
- [ ] Train a baseline CNN.
- [ ] Plot learning curves.
- [ ] Evaluate on the test set.
- [ ] Save the best model.

### Milestone 6 — Comparison and app
- [ ] Complete Notebook 06.
- [ ] Compare final models on the same test set.
- [ ] Create figures and tables.
- [ ] Build the Streamlit app.
- [ ] Test inference on additional images.

### Milestone 7 — Submission
- [ ] Clean notebooks and remove irrelevant experimental cells.
- [ ] Ensure notebooks run top to bottom.
- [ ] Add setup instructions to README.
- [ ] Include actual metrics and figures.
- [ ] Explain limitations and possible improvements.
- [ ] Prepare a live demonstration.

---

## 13. Suggested final report structure

1. **Introduction:** problem, objective, scope, six classes.
2. **Dataset:** TrashNet description, class distribution, sample images, limitations.
3. **Methodology:** pipeline, data preparation, classical processing, handcrafted descriptors, traditional classifiers, CNN.
4. **Implementation:** environment, repository architecture, application design.
5. **Experiments and results:** protocol, metrics, confusion matrices, comparison.
6. **Discussion:** strengths, weaknesses, error analysis, generalization limitations.
7. **Conclusion and future work:** summary, limitations, possible extensions such as transfer learning or a separately annotated detection dataset.

---

## 14. Scope decisions and common mistakes

- **Keep the core project classification-focused.** Detection and segmentation require additional annotations and implementation effort.
- **Do not claim segmentation ground truth.** TrashNet does not provide masks. You can demonstrate thresholding, morphology, and contours, but cannot report segmentation metrics without suitable masks.
- **Do not call classification object detection.** Classification predicts an image label; detection additionally predicts object locations, usually bounding boxes.
- **Do not force every classical operation into the classifier.** They can be demonstrated and analyzed separately.
- **Do not compare models on different test sets.** A fair comparison uses the same fixed test images.
- **Do not tune on the test set.** Use training and validation data for model selection.
- **Do not report unmeasured results.** All scores must come from actual experiments.
- **Be precise in the app.** A visual category prediction does not determine exact composition, contamination, or municipal recycling rules.

---

## 15. Recommended implementation priority

If time is limited, implement in this order:

1. Dataset exploration and fixed split.
2. Classical CV demonstrations.
3. HOG + SVM baseline.
4. CNN baseline.
5. HSV histogram + KNN.
6. LBP + Random Forest if time permits.
7. Model comparison.
8. Streamlit application.
9. Optional real-world external test or transfer learning.

This order secures a complete classical CV component, at least one traditional ML classifier, a deep-learning classifier, and a working demonstration before optional extensions.

---

## 16. References and documentation

### Dataset
- TrashNet: https://github.com/garythung/trashnet

### Library documentation
- Python: https://docs.python.org/3/
- NumPy: https://numpy.org/doc/
- OpenCV: https://docs.opencv.org/
- scikit-image: https://scikit-image.org/docs/stable/
- scikit-learn: https://scikit-learn.org/stable/
- TensorFlow: https://www.tensorflow.org/learn
- Streamlit: https://docs.streamlit.io/

### Course alignment

The traditional-ML plan follows the course concepts of feature extraction using HOG, LBP, and color histograms, followed by supervised classification using KNN, SVM, or Random Forest. The course examples include whole-image classification using color histograms with KNN and HOG-based classification with SVM. The classical-processing notebook is intended to demonstrate the image-processing operations covered in the course, while the CNN notebook addresses the deep-learning classification component.

---

## 17. Definition of done

- [ ] The six TrashNet classes load correctly.
- [ ] A documented fixed train/validation/test split exists.
- [ ] Classical image-processing operations are demonstrated and discussed.
- [ ] At least one handcrafted descriptor is used by a traditional ML classifier.
- [ ] A CNN is trained and evaluated.
- [ ] Final models are compared on the same test set.
- [ ] Metrics and confusion matrices are included.
- [ ] The Streamlit app loads an image and returns a prediction.
- [ ] Training and inference preprocessing are consistent.
- [ ] The report states limitations honestly and does not claim detection or segmentation unless separately implemented.
- [ ] Setup instructions allow another team member or instructor to reproduce the project.
