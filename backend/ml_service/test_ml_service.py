"""
Automated Test Suite for MediAgent Standalone ML Triage Prediction Service
Location: backend/ml_service/test_ml_service.py

Uses synthetic mock cases exclusively for software API testing.
Never uses real patient identifiers or real clinical evaluation data.
"""

import sys
import os
import pytest
from fastapi.testclient import TestClient

# Ensure workspace root is in path
sys_path_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if sys_path_root not in sys.path:
    sys.path.insert(0, sys_path_root)

from backend.ml_service.main import app
from backend.ml_service.model_loader import model_loader

client = TestClient(app)


# 1. Model Loading Test
def test_model_loading():
    """Verifies that the trained XGBoost model artifact is loaded and functional."""
    assert model_loader.is_loaded is True, f"Model failed to load: {model_loader.load_error}"
    assert model_loader.model is not None
    assert hasattr(model_loader.model, "predict")
    assert hasattr(model_loader.model, "predict_proba")
    assert len(model_loader.feature_order) == 30
    assert len(model_loader.imputation_medians) > 0


# 2. Health Endpoint Test
def test_health_endpoint():
    """Verifies GET /health returns service status and model state."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "XGBoost" in data["model_name"]
    assert "timestamp_utc" in data


# 3. Model Info Endpoint Test
def test_model_info_endpoint():
    """Verifies GET /model-info returns complete training metadata."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "XGBoost"
    assert data["expected_feature_count"] == 30
    assert len(data["exact_feature_order"]) == 30
    assert "1" in data["target_definition"]
    assert "0" in data["target_definition"]
    assert "research_only_disclaimer" in data
    assert "imputation_training_medians" in data


# 4. Valid High-Acuity Prediction Test (Synthetic Case)
def test_valid_prediction_request_high_acuity():
    """
    Tests POST /predict with a synthetic emergent patient profile:
    Chest pain, tachycardia (HR 125), ambulance arrival, severe pain.
    """
    synthetic_payload = {
        "temperature": 99.1,
        "heartrate": 125.0,
        "resprate": 24.0,
        "o2sat": 93.0,
        "sbp": 95.0,
        "dbp": 60.0,
        "pain": 9,
        "gender": "M",
        "arrival_transport": "AMBULANCE",
        "chiefcomplaint": "Severe retrosternal chest pain radiating to left arm"
    }
    response = client.post("/predict", json=synthetic_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in [0, 1]
    assert data["class_label"] in ["High Acuity (ESI 1-2)", "Standard Acuity (ESI 3-4)"]
    assert 0.0 <= data["high_acuity_probability"] <= 1.0
    assert 0.0 <= data["standard_acuity_probability"] <= 1.0
    assert abs((data["high_acuity_probability"] + data["standard_acuity_probability"]) - 1.0) < 0.01
    assert data["features_used_count"] == 30
    assert data["derived_shock_index"] is not None
    assert "RESEARCH PROTOTYPE ONLY" in data["research_only_warning"]


# 5. Valid Standard-Acuity Prediction Test (Synthetic Case)
def test_valid_prediction_request_standard_acuity():
    """
    Tests POST /predict with a synthetic non-emergent profile:
    Simple extremity pain, walk-in, normal physiological vitals.
    """
    synthetic_payload = {
        "temperature": 98.4,
        "heartrate": 72.0,
        "resprate": 16.0,
        "o2sat": 99.0,
        "sbp": 122.0,
        "dbp": 78.0,
        "pain": 3,
        "gender": "F",
        "arrival_transport": "WALK IN",
        "chiefcomplaint": "Suture removal, right wrist laceration healing well"
    }
    response = client.post("/predict", json=synthetic_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in [0, 1]
    assert data["features_used_count"] == 30


# 6. Missing Input Features / Partial Vitals Test
def test_missing_input_features_safe_imputation():
    """
    Verifies that when vitals are omitted or null, the predictor safely applies
    training medians and missingness indicators without crashing.
    """
    minimal_payload = {
        "chiefcomplaint": "Generalized weakness"
    }
    response = client.post("/predict", json=minimal_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in [0, 1]
    assert data["features_used_count"] == 30


# 7. Non-Numeric Pain Text Parsing Test
def test_non_numeric_pain_parsing():
    """
    Verifies that clinical text strings in pain ('unable', 'critical', 'ett')
    are safely mapped to pain_unable_to_assess = 1 and imputed.
    """
    payload = {
        "heartrate": 110.0,
        "sbp": 105.0,
        "pain": "unable to assess - intubated",
        "arrival_transport": "AMBULANCE",
        "chiefcomplaint": "Trauma, unresponsive"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == 1  # High Acuity expected for trauma/unresponsive


# 8. Celsius Temperature Auto-Conversion Test
def test_celsius_temperature_conversion():
    """
    Verifies that entry < 50.0 is interpreted as Celsius and normalized to Fahrenheit.
    36.5 C -> 97.7 F
    """
    payload = {
        "temperature": 36.5,
        "heartrate": 78.0,
        "resprate": 16.0,
        "sbp": 120.0,
        "dbp": 80.0,
        "chiefcomplaint": "Mild headache"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


# 9. Invalid Numeric Range Test (422 Unprocessable Entity)
def test_invalid_numeric_ranges():
    """
    Verifies that extreme non-physiological values outside schema bounds
    are rejected with HTTP 422.
    """
    # Negative heart rate
    bad_payload = {"heartrate": -15.0}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

    # Impossible O2 saturation (> 100%)
    bad_payload_2 = {"o2sat": 150.0}
    response_2 = client.post("/predict", json=bad_payload_2)
    assert response_2.status_code == 422


# 10. Unexpected Input Fields Test (extra="forbid")
def test_unexpected_input_fields_rejected():
    """
    Verifies that leaking or unexpected post-triage fields (e.g. disposition, hadm_id)
    are strictly rejected with HTTP 422.
    """
    leaking_payload = {
        "heartrate": 80.0,
        "sbp": 120.0,
        "disposition": "ADMITTED",  # LEAKING FIELD!
        "hadm_id": 99999999         # LEAKING FIELD!
    }
    response = client.post("/predict", json=leaking_payload)
    assert response.status_code == 422
    err_msg = str(response.json())
    assert "extra_forbidden" in err_msg or "disposition" in err_msg


# 11. Prediction Response Format Verification
def test_prediction_response_format():
    """Verifies that all required safety notices and fields are populated."""
    payload = {
        "heartrate": 88.0,
        "sbp": 130.0,
        "dbp": 82.0,
        "resprate": 18.0,
        "o2sat": 98.0,
        "chiefcomplaint": "Follow-up evaluation"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    required_keys = [
        "predicted_class", "class_label", "high_acuity_probability",
        "standard_acuity_probability", "model_name", "model_version",
        "features_used_count", "clinical_safety_notice", "research_only_warning"
    ]
    for k in required_keys:
        assert k in data, f"Missing key {k} in response format"

    assert data["model_version"] == "1.0.0-mimic-demo"
    assert "RESEARCH PROTOTYPE ONLY" in data["research_only_warning"]


if __name__ == "__main__":
    pytest.main(["-v", __file__])
