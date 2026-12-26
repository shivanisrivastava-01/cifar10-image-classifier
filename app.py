"""
Flask backend — loads the trained CNN once and classifies uploaded images.

    python app.py      ->  open http://127.0.0.1:5000
"""
import json
import os

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from model_def import CLASSES, CNN, MEAN, STD

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "cnn_model.pt")
METRICS_PATH = os.path.join(BASE, "model", "metrics.json")
SAMPLES_DIR = os.path.join(BASE, "static", "samples")

# ---------- load the model once at start-up ----------
model = None
if os.path.exists(MODEL_PATH):
    model = CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    print("Model loaded.")
else:
    print("\n  No trained model found. Run  python train.py  first.\n")

METRICS = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH) as f:
        METRICS = json.load(f)

to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload limit


def prepare(img):
    """Any photo -> 32x32 RGB tensor, the same size as CIFAR-10 images."""
    img = ImageOps.exif_transpose(img)                 # respect phone photo rotation
    if img.mode in ("RGBA", "LA", "P"):                # transparent PNG -> white background
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB")
    img = ImageOps.fit(img, (32, 32), Image.Resampling.LANCZOS)   # centre-crop to square + resize
    return to_tensor(img).unsqueeze(0)                 # (1, 3, 32, 32)


@app.route("/")
def home():
    samples = sorted(f for f in os.listdir(SAMPLES_DIR) if f.endswith(".png")) if os.path.isdir(SAMPLES_DIR) else []
    return render_template("index.html", metrics=METRICS, classes=CLASSES,
                           samples=samples, model_ready=model is not None)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify(error="The model isn't trained yet. Run  python train.py  and restart the app."), 503

    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Please choose an image first."), 400
    try:
        img = Image.open(file.stream)
        x = prepare(img)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't an image I can read. Try a JPG, PNG, WEBP or BMP."), 400

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].tolist()

    ranked = sorted(zip(CLASSES, probs), key=lambda p: p[1], reverse=True)
    top_class, top_prob = ranked[0]
    return jsonify(
        prediction=top_class,
        confidence=round(top_prob * 100, 1),
        probabilities=[{"label": c, "prob": round(p * 100, 1)} for c, p in ranked],
        low_confidence=top_prob < 0.5,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That image is bigger than 10 MB. Please use a smaller one."), 413


if __name__ == "__main__":
    app.run(debug=True)
