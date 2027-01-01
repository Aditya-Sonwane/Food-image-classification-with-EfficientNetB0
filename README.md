<div align="center">

# FoodVision 101

**Food image classification with EfficientNetB0**

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Food--101-green)](https://www.kaggle.com/datasets/dansbecker/food-101)

</div>

## Overview

FoodVision 101 is an image-classification application that recognizes food across **101 categories** using a fine-tuned EfficientNetB0 model trained on Food-101. Upload a food photo to view the predicted category and its confidence score.

## Interface

![FoodVision 101 interface](docs/ui-preview.png)

The application provides image upload and prediction, model performance information, and a short project overview.

## Model performance

| Metric | Result |
|---|---:|
| Test accuracy | **78.83%** |
| Top-5 accuracy | **94.86%** |
| Input size | 224 × 224 |
| Classes | 101 |

Metrics are from the supplied evaluation report. Confidence is a model score, not a guarantee of correctness.

## Run locally

Use Python 3.13 and install the dependencies listed in `requirements.txt`.

```bash
# Create and activate an environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Start the interface
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Model architecture

```text
224 × 224 RGB image
        ↓
EfficientNetB0 feature extractor
        ↓
Global Average Pooling
        ↓
Batch Normalization + Dropout
        ↓
Dense layer (101 units, softmax)
        ↓
Predicted food category
```

## Repository structure

```text
FoodVision-101/
├── app.py
├── src/predict.py
├── models/                 # Trained Keras models and class labels
├── notebooks/              # Main training notebook
├── data/samples/           # Example images
├── reports/                # Metrics and training figures
├── docs/ui-preview.png
├── requirements.txt
└── README.md
```

## Training

The main training notebook is `notebooks/01_food101_transfer_learning.ipynb`. It downloads Food-101 through KaggleHub:

```python
import kagglehub
path = kagglehub.dataset_download("dansbecker/food-101")
print(path)
```

The full dataset is not included in this repository. Training is not required to run predictions with the included trained model.

## Limitations

The classifier always chooses from the 101 Food-101 categories. It may be less accurate for mixed dishes, poor-quality images, unusual viewpoints, or foods outside those classes.

