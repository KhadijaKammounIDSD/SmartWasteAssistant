"""Streamlit interface for the Smart Waste Sorting Assistant."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import SUPPORTED_UPLOAD_TYPES, open_uploaded_image, project_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import load_inference_model, predict_image
from src.inference.yolo import predict_yolo_image


CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SIZE = (128, 128)
MODEL_OPTIONS = {
    "HOG + SVM": "hog_svm",
    "HSV histogram + KNN": "hsv_knn",
    "LBP + Random Forest": "lbp_rf",
    "CNN": "cnn",
    "YOLOv8 TACO object detector": "yolo",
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

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=SUPPORTED_UPLOAD_TYPES,
    )
    model_label = st.radio("Choose model", list(MODEL_OPTIONS))
    if uploaded_file is None:
        st.info("Upload an image to begin.")
        return

    try:
        image = open_uploaded_image(uploaded_file)
    except ValueError as error:
        st.error(str(error))
        return

    st.image(image, caption="Uploaded image", use_container_width=True)
    if not st.button("Analyze image", type="primary"):
        return

    temporary_path = project_root() / "app" / ".uploaded_image.png"
    try:
        image.save(temporary_path, format="PNG")
        model_name = MODEL_OPTIONS[model_label]
        prediction_model = get_model(model_name)
        if model_name == "yolo":
            detections, result = predict_yolo_image(
                temporary_path, prediction_model, confidence_threshold=0.25
            )
        else:
            predicted_class, score = predict_image(
                temporary_path, prediction_model, model_name, CLASS_NAMES, IMAGE_SIZE
            )
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Unable to run inference: {error}")
        return
    finally:
        temporary_path.unlink(missing_ok=True)

    if model_name == "yolo":
        if result is None:
            st.info("The detector returned no results.")
        elif not detections:
            st.image(image, caption="No objects detected at confidence 0.25")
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
        st.success(f"Predicted category: {predicted_class.upper()}")
        st.metric("Model confidence", f"{score:.2%}")
    st.caption(
        "Predictions do not establish exact material "
        "composition, contamination, or local recycling rules."
    )


if __name__ == "__main__":
    main()
