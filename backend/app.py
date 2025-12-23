from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import transforms
import os

from model import CNN

app = Flask(__name__)
CORS(app)

# =========================
# Device
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load Model
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "brain_tumor_model.pth")

model = CNN(in_channels=1, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# =========================
# Transform
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# =========================
# Prediction Function
# =========================
def predict_image(img_bytes):
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    img = img.reshape(128, 128, 1)

    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        scores = model(img)
        probs = F.softmax(scores, dim=1)
        tumor_prob = probs[0][1].item()

        pred_class = "Tumor" if tumor_prob > 0.5 else "No Tumor"
        confidence = tumor_prob if pred_class == "Tumor" else 1 - tumor_prob

    return pred_class, confidence

# =========================
# API Route
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    img_bytes = file.read()

    pred_class, confidence = predict_image(img_bytes)

    return jsonify({
        "prediction": pred_class,
        "confidence": round(confidence, 4)
    })

# =========================
# Run (Render compatible)
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
