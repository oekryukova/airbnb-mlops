from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="Airbnb Price API")

_model = None


def set_model(model) -> None:
    global _model
    _model = model


def clear_model() -> None:
    global _model
    _model = None


def get_model():
    return _model


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: List[Dict[str, Any]] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: List[float]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    try:
        df = pd.DataFrame(req.records)
        preds = model.predict(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
    return PredictResponse(predictions=[float(p) for p in preds])
