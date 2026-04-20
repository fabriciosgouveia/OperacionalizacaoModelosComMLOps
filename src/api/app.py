# src/api/app.py
import sys
from pathlib import Path
from flask import Flask, request, jsonify
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

app = Flask(__name__)

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
model = joblib.load(MODEL_PATH)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": True})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Aceitar tanto um único registro quanto lista
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = pd.DataFrame(data)

    preds = model.predict(df)
    # Se for classificador com probas:
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df)[:, 1].tolist()

    response = {
        "predictions": preds.tolist()
    }
    if proba is not None:
        response["default_proba"] = proba

    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)