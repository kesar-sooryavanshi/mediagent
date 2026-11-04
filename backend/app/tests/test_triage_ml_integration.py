import pytest
from unittest.mock import patch, MagicMock
import requests
from app.agents.triage_agent import TriageAgent

def test_triage_agent_ml_integration_success():
    """
    Test TriageAgent successfully communicating with the ML prediction service.
    """
    agent = TriageAgent()
    case_data = {
        "case_number": "MED-TEST-001",
        "chief_complaint": "Chest pain, shortness of breath",
        "symptoms": "substernal pressure radiating to left arm",
        "patient_gender": "M",
        "patient_age": 62,
        "arrival_transport": "AMBULANCE",
        "vitals": {
            "temperature": 37.1,
            "heart_rate": 115,
            "respiratory_rate": 24,
            "spo2": 93.0,
            "systolic_bp": 145,
            "diastolic_bp": 92,
            "pain": 8
        }
    }

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "predicted_class": 1,
        "class_label": "High Acuity (ESI 1-2)",
        "high_acuity_probability": 0.842,
        "standard_acuity_probability": 0.158,
        "model_name": "XGBoost",
        "model_version": "1.0.0-mimic-demo",
        "features_used_count": 30,
        "derived_shock_index": 0.79,
        "derived_pulse_pressure": 53.0,
        "derived_mean_arterial_pressure": 109.67,
        "clinical_safety_notice": "ML inference completed.",
        "research_only_warning": "RESEARCH PROTOTYPE ONLY"
    }

    with patch("requests.post", return_value=mock_response) as mock_post:
        result = agent.run(case_data, retrieved_evidence=[])
        payload = result["output_payload"]
        
        # Verify request parameters
        assert mock_post.called
        call_args, call_kwargs = mock_post.call_args
        assert call_kwargs["json"]["chiefcomplaint"] == "Chest pain, shortness of breath"
        assert call_kwargs["json"]["heartrate"] == 115
        assert call_kwargs["json"]["pain"] == 8

        # Verify ML prediction payload in agent output
        ml_pred = payload["ml_model_prediction"]
        assert ml_pred["status"] == "SUCCESS"
        assert ml_pred["predicted_class"] == 1
        assert ml_pred["class_label"] == "High Acuity (ESI 1-2)"
        assert ml_pred["high_acuity_probability"] == 0.842
        assert ml_pred["standard_acuity_probability"] == 0.158
        assert ml_pred["features_used_count"] == 30
        assert "ML XGBoost Model" in payload["rationale"]

def test_triage_agent_ml_service_unavailable():
    """
    Test TriageAgent behavior when ML service is down/unreachable.
    Must NOT crash, must NOT fabricate predictions, and must preserve rule-based ESI.
    """
    agent = TriageAgent()
    case_data = {
        "case_number": "MED-TEST-002",
        "chief_complaint": "Severe asthma exacerbation",
        "symptoms": "wheezing, cyanosis",
        "vitals": {
            "heart_rate": 125,
            "spo2": 89.0,
            "respiratory_rate": 28
        }
    }

    with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        result = agent.run(case_data, retrieved_evidence=[])
        payload = result["output_payload"]

        # Rule-based ESI should still escalate due to SpO2 < 92% and tachycardia
        assert payload["recommended_esi"] == 2
        assert payload["priority"] == "HIGH"

        # ML prediction must indicate UNAVAILABLE status without fake probabilities
        ml_pred = payload["ml_model_prediction"]
        assert ml_pred["status"] == "UNAVAILABLE"
        assert "unreachable" in ml_pred["error"]
        assert "high_acuity_probability" not in ml_pred
        assert "predicted_class" not in ml_pred
        assert "Triage decision rules active" in payload["rationale"]

def test_triage_agent_ml_service_timeout():
    """
    Test TriageAgent behavior when ML service times out.
    """
    agent = TriageAgent()
    case_data = {
        "case_number": "MED-TEST-003",
        "chief_complaint": "Mild ankle sprain",
        "symptoms": "swelling on lateral malleolus",
        "vitals": {"heart_rate": 72, "spo2": 99}
    }

    with patch("requests.post", side_effect=requests.exceptions.Timeout("Request timed out")):
        result = agent.run(case_data, retrieved_evidence=[])
        payload = result["output_payload"]

        assert payload["recommended_esi"] == 4
        ml_pred = payload["ml_model_prediction"]
        assert ml_pred["status"] == "TIMEOUT"
        assert "timed out" in ml_pred["error"]
        assert "high_acuity_probability" not in ml_pred

def test_triage_agent_ml_service_invalid_response():
    """
    Test TriageAgent behavior when ML service returns HTTP 422 or 500 error.
    """
    agent = TriageAgent()
    case_data = {
        "case_number": "MED-TEST-004",
        "chief_complaint": "Fever",
        "vitals": {}
    }

    mock_response = MagicMock()
    mock_response.status_code = 422
    mock_response.text = '{"detail": "Validation error: invalid vital range"}'

    with patch("requests.post", return_value=mock_response):
        result = agent.run(case_data, retrieved_evidence=[])
        payload = result["output_payload"]

        ml_pred = payload["ml_model_prediction"]
        assert ml_pred["status"] == "ERROR"
        assert "HTTP 422" in ml_pred["error"]
        assert "high_acuity_probability" not in ml_pred

def test_triage_agent_missing_features_handled():
    """
    Test TriageAgent sends payload properly even when vitals are sparse or missing.
    """
    agent = TriageAgent()
    case_data = {
        "case_number": "MED-TEST-005",
        "chief_complaint": "Headache",
        "symptoms": "throbbing pain",
        "vitals": {}  # all missing
    }

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "predicted_class": 0,
        "class_label": "Standard/Lower Acuity (ESI 3-4)",
        "high_acuity_probability": 0.12,
        "standard_acuity_probability": 0.88,
        "model_name": "XGBoost",
        "model_version": "1.0.0-mimic-demo",
        "features_used_count": 30,
        "derived_shock_index": None,
        "derived_pulse_pressure": None,
        "derived_mean_arterial_pressure": None,
        "clinical_safety_notice": "Sparse vitals handled via imputation flags.",
        "research_only_warning": "RESEARCH PROTOTYPE ONLY"
    }

    with patch("requests.post", return_value=mock_response) as mock_post:
        result = agent.run(case_data, retrieved_evidence=[])
        payload = result["output_payload"]

        call_args, call_kwargs = mock_post.call_args
        sent_json = call_kwargs["json"]
        assert sent_json["temperature"] is None
        assert sent_json["heartrate"] is None
        assert sent_json["chiefcomplaint"] == "Headache"

        ml_pred = payload["ml_model_prediction"]
        assert ml_pred["status"] == "SUCCESS"
        assert ml_pred["predicted_class"] == 0
        assert ml_pred["standard_acuity_probability"] == 0.88
