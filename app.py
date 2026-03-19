from flask import Flask, request, render_template
import torch
import os

from models.model import Model
from utils.feature import extract_features

app = Flask(__name__)

# 🔥 Manually define (VERY IMPORTANT)
input_dim = 180
num_classes = 4

# Load model
model = Model(input_dim, 128, num_classes)
model.load_state_dict(torch.load("model.pth", map_location='cpu'))
model.eval()

# Emotion labels (for display 🔥)
emotion_labels = ["neutral", "happy", "sad", "angry"]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            path = "temp.wav"
            file.save(path)

            features = extract_features(path)
            features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

            output = model(features)
            pred = torch.argmax(output, dim=1).item()

            # 🔥 Convert number → emotion
            prediction = f"Emotion: {emotion_labels[pred]}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)