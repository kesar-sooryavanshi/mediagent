"""
MediAgent Standalone Machine Learning Triage Prediction Service
Location: backend/ml_service/main.py

A standalone FastAPI service providing inference endpoints for the
calibrated MIMIC-IV-ED XGBoost triage classification model.
"""

import sys
import os
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is in sys.path
sys_path_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if sys_path_root not in sys.path:
    sys.path.insert(0, sys_path_root)

from backend.ml_service.schemas import (
    HealthResponse,
    ModelInfoResponse,
    TriagePredictionRequest,
    TriagePredictionResponse
)
from backend.ml_service.model_loader import model_loader
from backend.ml_service.predictor import triage_predictor

app = FastAPI(
    title="MediAgent ML Triage Prediction API",
    description="Standalone inference API for Emergency Department Acuity Classification (MIMIC-IV-ED Demo).",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """
    Returns service health and model loading status.
    """
    now_utc = datetime.now(timezone.utc).isoformat()
    if not model_loader.is_loaded:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_name="None",
            timestamp_utc=now_utc
        )
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=model_loader.metadata.get("selected_candidate_model", "XGBoost"),
        timestamp_utc=now_utc
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model Info"])
def get_model_info():
    """
    Returns metadata, training date, target definition, and exact feature list.
    """
    if not model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact not loaded. Error: {model_loader.load_error}"
        )
    return model_loader.get_info()


@app.post("/predict", response_model=TriagePredictionResponse, tags=["Inference"])
def predict_triage_acuity(request: TriagePredictionRequest):
    """
    Executes binary triage acuity prediction for an emergency encounter.

    - Input: Pre-triage and at-triage vital signs, pain score, demographics, arrival mode, and chief complaint.
    - Output: Predicted class (1 = High Acuity [ESI 1-2], 0 = Standard Acuity [ESI 3-4]), class probabilities, and safety warnings.
    """
    if not model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact not loaded. Error: {model_loader.load_error}"
        )

    try:
        response = triage_predictor.predict(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference processing error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.ml_service.main:app", host="127.0.0.1", port=8001, reload=True)
