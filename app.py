"""FoodVision 101 — simple food image classification interface."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "food101_efficientnetb0_best.keras"
LABELS_PATH = ROOT / "models" / "class_names.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
IMAGE_SIZE = 224

st.set_page_config(
    page_title="FoodVision 101",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #f7f8fc; }
      [data-testid="stHeader"] { background: rgba(247,248,252,.92); }
      .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px; }
      .hero { padding: 1.55rem 1.8rem; border-radius: 20px;
              background: linear-gradient(115deg,#172554 0%,#1d4ed8 60%,#0f766e 100%);
              color: white; margin-bottom: 1.4rem; }
      .hero h1 { color: white; font-size: 2.35rem; margin: 0 0 .35rem; }
      .hero p { color: #dbeafe; margin: 0; font-size: 1rem; }
      .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .7rem;
                 font-weight: 700; color: #bfdbfe; margin-bottom: .5rem; }
      .result-card { background: white; border: 1px solid #e5e7eb; border-radius: 18px;
                     padding: 1.25rem 1.4rem; }
      .result-label { color: #64748b; font-size: .8rem; text-transform: uppercase;
                      letter-spacing: .1em; font-weight: 700; }
      .result-name { color: #172554; font-size: 1.8rem; font-weight: 750; margin-top: .3rem; }
      section[data-testid="stSidebar"] { background: #fff; }
      div[data-testid="stMetric"] { background: white; border: 1px solid #e5e7eb;
        padding: 1rem; border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained EfficientNetB0 model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_data
def load_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Class label file not found: {LABELS_PATH}")
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def prepare_image(image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    return image, batch


def classify_image(model, batch: np.ndarray, labels: list[str]) -> tuple[str, float]:
    probabilities = model.predict(batch, verbose=0)[0]
    class_index = int(np.argmax(probabilities))
    food_name = labels[class_index].replace("_", " ").title()
    return food_name, float(probabilities[class_index])


def show_header():
    st.markdown(
        """<div class="hero"><div class="eyebrow">AI-powered food recognition</div>
        <h1>FoodVision 101</h1>
        <p>Upload a food photo and let EfficientNetB0 identify it.</p></div>""",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown("# 🍽️ FoodVision 101")
    st.caption("EfficientNetB0 · Food-101 · 101 categories")
    page = st.radio(
        "NAVIGATION", ["Recognize Food", "Model Insights", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**How it works**")
    st.caption("1. Upload a food photo.\n\n2. Select Analyze.\n\n3. View the predicted food category and confidence.")
    st.divider()
    st.caption("Predictions are limited to the 101 Food-101 classes.")

show_header()

if page == "Recognize Food":
    st.markdown("## Recognize a food image")
    st.write("Upload a JPG, JPEG, or PNG image to identify its food category.")

    upload_col, preview_col = st.columns([1, 1], gap="large")
    with upload_col:
        uploaded = st.file_uploader(
            "Choose a food image", type=["jpg", "jpeg", "png"],
            help="For best results, use a clear photo with the food visible.",
        )
        analyze = st.button(
            "✨ Analyze image", type="primary", use_container_width=True,
            disabled=uploaded is None,
        )

    image = None
    if uploaded is not None:
        try:
            image = Image.open(uploaded)
        except Exception:
            st.error("This file could not be opened as an image. Please upload a JPG or PNG.")

    with preview_col:
        if image is not None:
            st.image(image, caption="Uploaded image", use_container_width=True)
        else:
            st.markdown(
                """<div class="result-card" style="min-height:290px;display:flex;
                flex-direction:column;justify-content:center;align-items:center;text-align:center">
                <div style="font-size:3rem">🥗</div><h3>Your image preview</h3>
                <p style="color:#64748b">Your uploaded food photo will appear here.</p></div>""",
                unsafe_allow_html=True,
            )

    if analyze and image is not None:
        try:
            original, batch = prepare_image(image)
            with st.spinner("Analyzing your image..."):
                model = load_model()
                labels = load_labels()
                food_name, confidence = classify_image(model, batch, labels)
            st.markdown("### Recognition result")
            st.markdown(
                f"""<div class="result-card">
                <div class="result-label">Predicted food</div>
                <div class="result-name">{food_name}</div>
                <div style="color:#64748b;margin-top:.45rem">Model confidence: <b>{confidence:.1%}</b></div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption(
                "The model selects one category from the 101 Food-101 classes. "
                "Confidence is a model score, not a guarantee of correctness."
            )
        except Exception as exc:
            st.error(f"Could not analyze this image: {exc}")
            st.info("Check that the trained model and class_names.json are present in the models/ folder and dependencies are installed.")

elif page == "Model Insights":
    st.markdown("## Model performance")
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        test = metrics.get("test_metrics", {})
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{test.get('accuracy', 0):.2%}")
        b.metric("Top-5 accuracy", f"{test.get('top5_accuracy', 0):.2%}")
        c.metric("Test loss", f"{test.get('loss', 0):.4f}")
    except Exception:
        st.info("Training metrics file was not found.")

    st.markdown("### Training results")
    for title, path in [
        ("Learning curves", ROOT / "reports/figures/learning_curves.png"),
        ("Food-101 dataset examples", ROOT / "reports/figures/dataset_samples.png"),
        ("Most challenging classes", ROOT / "reports/figures/hardest_dishes.png"),
    ]:
        if path.exists():
            with st.expander(title, expanded=(title == "Learning curves")):
                st.image(str(path), use_container_width=True)

    st.markdown("### Model architecture")
    st.code(
        "Input image (224 × 224 × 3)\n"
        "      ↓\nEfficientNetB0 feature extractor\n"
        "      ↓\nGlobal Average Pooling\n"
        "      ↓\nBatch Normalization + Dropout (0.40)\n"
        "      ↓\nDense layer (101 units, softmax)",
        language="text",
    )

else:
    st.markdown("## About FoodVision 101")
    st.write(
        "FoodVision 101 is an image-classification project that uses transfer learning "
        "with EfficientNetB0 to recognize images across the 101 categories in the "
        "Food-101 dataset."
    )
    x, y, z = st.columns(3)
    x.metric("Food categories", "101")
    y.metric("Input resolution", "224 × 224")
    z.metric("Backbone", "EfficientNetB0")
    st.markdown("### Technology")
    st.write("Python · TensorFlow / Keras · EfficientNetB0 · Streamlit · NumPy · Pillow")
    st.markdown("### Dataset")
    st.write("Food-101 contains 101 food categories and 101,000 images. The complete dataset is not included in this repository.")
    st.markdown("### Limitation")
    st.write(
        "The classifier always selects one of the 101 known categories. It may be less "
        "reliable for mixed dishes, unusual viewpoints, low-quality photos, or foods "
        "outside the training dataset."
    )

st.divider()
st.caption("FoodVision 101 · Food image classification with EfficientNetB0")
