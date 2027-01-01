"""Run Food-101 predictions with the fine-tuned EfficientNetB0 model."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "food101_efficientnetb0_best.keras"
LABELS_PATH = ROOT / "models" / "class_names.json"
IMAGE_SIZE = 224

def load_assets():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError("Model files are missing. See models/README.md.")
    return tf.keras.models.load_model(MODEL_PATH), json.loads(LABELS_PATH.read_text())

def predict(image_path, top_k=5):
    model, labels = load_assets()
    image = tf.keras.utils.load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    array = tf.keras.utils.img_to_array(image)[None, ...]
    probabilities = model.predict(array, verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][:top_k]
    return [(labels[i].replace("_", " "), float(probabilities[i])) for i in indices]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a food image using Food-101 EfficientNetB0.")
    parser.add_argument("image", help="Path to a JPG/PNG food image")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    for rank, (name, score) in enumerate(predict(args.image, max(1, args.top_k)), 1):
        print(f"{rank}. {name}: {score:.2%}")
