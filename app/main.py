import os
import json
import time
import uuid
import joblib
from typing import Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.environ.get("MODEL_PATH", "/opt/airflow/dags/data/rf_model.json")
FEATURES_PATH = os.environ.get("FEATURES_PATH", "/opt/airflow/dags/data/rf_features.json")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")

app = FastAPI(title="Fraud Detection API", version=MODEL_VERSION)

_model = None
_features = None

def _load():
    global _model, _features
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH) as f:
            _features = json.load(f)
    return _model, _features

class PredictRequest(BaseModel):
    features: Dict[str, float]

class PredictResponse(BaseModel):
    request_id: str
    fraud_probability: float
    model_version: str
    latency_ms: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/version")
def version():
    return {"model_version": MODEL_VERSION}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.features:
        raise HTTPException(status_code=400, detail="empty features")
    request_id = str(uuid.uuid4())
    t0 = time.time()
    try:
        model, features = _load()
        row = [float(req.features.get(f, 0.0)) for f in features]
        proba = float(model.predict_proba([row])[0, 1])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    latency_ms = (time.time() - t0) * 1000
    # structured log for monitoring
    print(json.dumps({
        "request_id": request_id,
        "latency_ms": round(latency_ms, 2),
        "status": "ok",
        "model_version": MODEL_VERSION,
        "input_keys": len(req.features),
    }))
    return PredictResponse(
        request_id=request_id,
        fraud_probability=proba,
        model_version=MODEL_VERSION,
        latency_ms=latency_ms,
    )