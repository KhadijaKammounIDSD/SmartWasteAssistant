"""Streamlit interface for the Smart Waste Sorting Assistant."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from utils import SUPPORTED_UPLOAD_TYPES, open_uploaded_image, project_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import read_split
from src.inference.predict import load_inference_model, predict_image
from src.inference.yolo import DEFAULT_CONFIDENCE, predict_yolo_image


CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SIZE = (128, 128)
MODEL_OPTIONS = {
    "CNN transfer learning (pretrained EfficientNetV2)": "transfer",
    "CNN (trained from scratch)": "cnn",
    "HSV + HOG + LBP + SVM": "combined_svm",
    "HOG + SVM": "hog_svm",
    "HSV histogram + KNN": "hsv_knn",
    "LBP + Random Forest": "lbp_rf",
    "YOLO TACO object detector": "yolo",
}


@st.cache_resource
def get_model(model_name: str):
    """Cache fitted models so the app does not reload them on every interaction."""
    return load_inference_model(model_name, project_root() / "models")


def main() -> None:
    st.set_page_config(page_title="Smart Waste Sorting Assistant", page_icon="♻️")
    st.title("Smart Waste Sorting Assistant")
    st.caption(
        "Classify a whole image or detect and localize waste objects. "
        "The YOLO option uses TACO categories and requires trained weights."
    )

    model_label = st.radio("Choose model", list(MODEL_OPTIONS))
    model_name = MODEL_OPTIONS[model_label]
    image_source = st.radio(
        "Choose image source",
        ["Test image", "Upload image"],
        horizontal=True,
    )
    selected_test_image = None
    selected_test_label = None
    uploaded_file = None
    if image_source == "Test image":
        if model_name == "yolo":
            test_images_dir = project_root() / "detection" / "images" / "test"
            test_images = sorted(
                path
                for path in test_images_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower().lstrip(".") in SUPPORTED_UPLOAD_TYPES
            )
            if not test_images:
                st.error(f"No TACO test images found in {test_images_dir}.")
                return
            selected_test_image = st.selectbox(
                "Choose a TACO detection test image",
                test_images,
                format_func=lambda path: str(path.relative_to(test_images_dir)),
                key="taco_test_image",
            )
        else:
            manifest_path = project_root() / "data" / "splits" / "test.csv"
            try:
                test_frame = read_split(manifest_path)
            except (OSError, ValueError) as error:
                st.error(f"Unable to load the TrashNet test manifest: {error}")
                return

            test_images = []
            missing_count = 0
            for row in test_frame.itertuples(index=False):
                image_path = Path(row.filepath)
                if not image_path.is_absolute():
                    image_path = project_root() / image_path
                if image_path.is_file():
                    test_images.append((image_path, str(row.label)))
                else:
                    missing_count += 1
            if missing_count:
                st.warning(
                    f"{missing_count} of {len(test_frame)} TrashNet test images are "
                    "unavailable at the paths in data/splits/test.csv."
                )
            if not test_images:
                st.error(
                    "No TrashNet test images are accessible. Restore the dataset "
                    "files or regenerate the fixed split manifest."
                )
                return
            selected_test_image, selected_test_label = st.selectbox(
                "Choose a TrashNet classification test image",
                test_images,
                format_func=lambda entry: entry[0].name,
                key="trashnet_test_image",
            )
    else:
        uploaded_file = st.file_uploader(
            "Upload a waste image",
            type=SUPPORTED_UPLOAD_TYPES,
        )
    if selected_test_image is None and uploaded_file is None:
        st.info("Choose a test image or upload an image to begin.")
        return

    try:
        if selected_test_image is not None:
            with Image.open(selected_test_image) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
        else:
            if uploaded_file is None:
                st.info("Choose a test image or upload an image to begin.")
                return
            image = open_uploaded_image(uploaded_file)
    except (OSError, ValueError) as error:
        st.error(f"Unable to read the selected image: {error}")
        return

    if selected_test_image is None:
        image_caption = "Uploaded image"
    elif selected_test_label is None:
        image_caption = f"TACO test image: {selected_test_image.name}"
    else:
        image_caption = f"TrashNet test image: {selected_test_image.name}"
    st.image(image, caption=image_caption, use_container_width=True)

    confidence_threshold = None
    if model_name == "yolo":
        try:
            detector_config = getattr(get_model("yolo"), "inference_config", {}) or {}
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Unable to load the YOLO detector: {error}")
            return
        tuned = float(detector_config.get("conf", DEFAULT_CONFIDENCE))
        confidence_threshold = st.slider(
            "Detection confidence threshold",
            min_value=0.01,
            max_value=0.95,
            value=round(tuned, 2),
            step=0.01,
            help=(
                "The default is the threshold that maximized mean F1 on the TACO "
                "validation split. Lower it to find more objects (more false "
                "alarms); raise it for fewer, more certain detections."
            ),
        )

    if not st.button("Analyze image", type="primary"):
        return

    temporary_path = None
    try:
        image_path = selected_test_image
        if image_path is None:
            temporary_path = project_root() / "app" / ".uploaded_image.png"
            image.save(temporary_path, format="PNG")
            image_path = temporary_path
        prediction_model = get_model(model_name)
        if model_name == "yolo":
            detections, result = predict_yolo_image(
                image_path, prediction_model, confidence_threshold=confidence_threshold
            )
        else:
            predicted_class, score = predict_image(
                image_path, prediction_model, model_name, CLASS_NAMES, IMAGE_SIZE
            )
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Unable to run inference: {error}")
        return
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    if model_name == "yolo":
        if result is None:
            st.info("The detector returned no results.")
        elif not detections:
            st.image(
                image,
                caption=f"No objects detected at confidence {confidence_threshold:.2f}",
            )
        else:
            st.image(
                result.plot(),
                caption="YOLO object detections",
                channels="BGR",
                use_container_width=True,
            )
            st.dataframe(
                pd.DataFrame([
                    {
                        "Class": detection["class_name"],
                        "Confidence": f"{detection['confidence']:.1%}",
                        "Box (x1, y1, x2, y2)": [
                            round(value, 1) for value in detection["box"]
                        ],
                    }
                    for detection in detections
                ]),
                hide_index=True,
                use_container_width=True,
            )
    else:
        if selected_test_label is None:
            st.success(f"Predicted category: {predicted_class.upper()}")
        elif predicted_class.casefold() == selected_test_label.casefold():
            st.success(
                f"Correct prediction: {predicted_class.upper()} "
                f"(ground truth: {selected_test_label.upper()})"
            )
        else:
            st.warning(
                f"Predicted: {predicted_class.upper()} · "
                f"Ground truth: {selected_test_label.upper()}"
            )
        st.metric("Model confidence", f"{score:.2%}")
    st.caption(
        "Predictions do not establish exact material "
        "composition, contamination, or local recycling rules."
    )


if __name__ == "__main__":
    main()
