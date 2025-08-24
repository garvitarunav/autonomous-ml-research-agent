"""
deploy/api.py
What: FastAPI service that loads the saved pipeline and serves predictions.
Prev: eval.py must have saved artifacts/best_model.joblib.
Next: Clients call /predict with text to get class prediction.
"""
import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "artifacts/best_model.joblib"
app = FastAPI(title="Agentic ML – IMDB Sentiment API")

class PredictIn(BaseModel):
    text: str

@app.on_event("startup")
def _load_model():
    global MODEL
    if not os.path.exists(MODEL_PATH):
        MODEL = None
        print(f"[API] No model found at {MODEL_PATH}. Train first via main.py.")
    else:
        MODEL = joblib.load(MODEL_PATH)
        print("[API] Model loaded.")

@app.get("/")
def root():
    return {"status": "ok", "model_loaded": MODEL is not None}

@app.post("/predict")
def predict(inp: PredictIn):
    if MODEL is None:
        return {"error": "Model not loaded. Please train first."}
    pred = MODEL.predict([inp.text])[0]
    return {"prediction": int(pred)}
