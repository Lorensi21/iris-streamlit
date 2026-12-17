import os
import sys
import json
from pathlib import Path

import streamlit as st

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from predict import predict

st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Iris Flower Species Predictor")
st.write(
    "This web application uses a machine learning model trained on the classic "
    "**Iris dataset** to predict the species of an iris flower based on its physical measurements."
)

st.markdown("---")
st.subheader("Enter Flower Measurements (in cm):")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal length (cm)",
        min_value=0.1,
        max_value=15.0,
        value=5.1,
        step=0.1,
        format="%.1f",
        help="Length of the flower's sepal in centimeters."
    )
    sepal_width = st.number_input(
        "Sepal width (cm)",
        min_value=0.1,
        max_value=15.0,
        value=3.5,
        step=0.1,
        format="%.1f",
        help="Width of the flower's sepal in centimeters."
    )

with col2:
    petal_length = st.number_input(
        "Petal length (cm)",
        min_value=0.1,
        max_value=15.0,
        value=1.4,
        step=0.1,
        format="%.1f",
        help="Length of the flower's petal in centimeters."
    )
    petal_width = st.number_input(
        "Petal width (cm)",
        min_value=0.1,
        max_value=15.0,
        value=0.2,
        step=0.1,
        format="%.1f",
        help="Width of the flower's petal in centimeters."
    )

st.markdown("---")

if st.button("Predict", type="primary", use_container_width=True):
    features = [sepal_length, sepal_width, petal_length, petal_width]

    try:
        predicted_species = predict(features)
        st.success(f"### Predicted species: **{predicted_species}**")
        st.info(
            f"Input features passed to model: `Sepal Length: {sepal_length} cm`, "
            f"`Sepal Width: {sepal_width} cm`, `Petal Length: {petal_length} cm`, "
            f"`Petal Width: {petal_width} cm`"
        )
    except ValueError as e:
        st.warning(str(e))
    except Exception as e:
        st.error(f"Error during prediction: {e}")


st.markdown("---")
st.subheader("Model information")

meta_path = Path(CURRENT_DIR) / "model_meta.json"
if meta_path.exists():
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics = metadata["metrics"]
        st.write(f"Version: {metadata['version']}")
        st.write(f"Best model: {metadata['best_model']}")
        st.write(f"MLflow run: {metadata['mlflow_run_id']}")
        st.write(f"Accuracy: {metrics['accuracy']:.4f}")
        st.write(f"F1-macro: {metrics['f1_macro']:.4f}")
        if "registry_version" in metadata:
            st.write(f"Registry version: {metadata['registry_version']}")
    except (KeyError, TypeError, ValueError, OSError) as error:
        st.warning(f"Model metadata could not be read: {error}")
else:
    st.info("Run python train_model.py to generate model metadata.")

st.link_button("Open MLflow UI", "http://localhost:5000")

