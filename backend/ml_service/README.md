# MediAgent Standalone ML Triage Prediction Service

**Service Name**: MediAgent ML Service  
**Architecture**: FastAPI + Uvicorn + XGBoost  
**Directory**: `backend/ml_service/`  
**Model Version**: `1.0.0-mimic-demo`  
**Status**: Experimental Research Prototype  

---

## 1. Overview

This is a standalone, lightweight microservice designed to serve real-time Emergency Department (ED) triage predictions using the calibrated **XGBoost Classifier** trained on the MIMIC-IV-ED Demo dataset.

### Key Capabilities:
- **Strict Preprocessing Parity**: Replicates the exact training preprocessing pipeline (Celsius conversion, DBP anomaly filtering, non-verbal pain parsing, derived shock index/pulse pressure/MAP calculation, chief complaint keyword flag extraction, and train-median imputation).
- **Exact 30-Feature Vector Alignment**: Formats the inference input into the exact feature order expected by the model.
- **Data Leakage Defense**: Rejects any request containing unexpected post-triage fields (e.g. `disposition`, `hadm_id`) with HTTP 422 (`extra="forbid"`).
- **Clinical Safety Calibration**: Minimizes life-threatening under-triage of emergent patients.

---

## 2. Model Artifact Requirements

The service requires the following pre-trained artifacts located in `training/models/`:
- `selected_model.joblib`: The serialized XGBoost classifier bundle and feature order.
- `model_metadata.json`: Complete training metadata, training date, and train imputation medians.

---

## 3. Installation & Setup

From the project root:

```bash
# 1. Activate the Python virtual environment
.\venv\Scripts\activate

# 2. Install dependencies
pip install -r backend/ml_service/requirements.txt
```

---

## 4. Starting the Service

Start the FastAPI application on port 8001 (separate from the main MediAgent API on port 8000):

```bash
python -m uvicorn backend.ml_service.main:app --host 127.0.0.1 --port 8001 --reload
```

Interactive documentation will be available at:
- **Swagger UI**: `http://127.0.0.1:8001/docs`
- **ReDoc**: `http://127.0.0.1:8001/redoc`

---

## 5. API Endpoints

### 5.1 GET `/health`
Returns the operational health of the service and confirms the model artifact is loaded.

**Response (200 OK)**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "XGBoost",
  "timestamp_utc": "2026-10-31T16:30:00Z"
}
```

---

### 5.2 GET `/model-info`
Provides complete transparency into model provenance, target definitions, and feature order.

**Response (200 OK)**:
```json
{
  "model_name": "XGBoost",
  "model_version": "1.0.0-mimic-demo",
  "training_date_utc": "2026-10-31T16:25:47.382431+00:00",
  "dataset": "MIMIC-IV-ED Demo v2.2 (Verified preprocessed)",
  "target_definition": {
    "1": "High Acuity (ESI 1-2)",
    "0": "Standard Acuity (ESI 3-4)"
  },
  "expected_feature_count": 30,
  "exact_feature_order": [
    "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp",
    "pain_numeric", "shock_index", "pulse_pressure", "mean_arterial_pressure",
    "shock_index_elevated", "temperature_na", "heartrate_na", "resprate_na",
    "o2sat_na", "sbp_na", "dbp_na", "pain_na", "pain_unable_to_assess",
    "gender_male", "arrival_ambulance", "cc_chest_pain", "cc_shortness_of_breath",
    "cc_abdominal_pain", "cc_altered_mental", "cc_neurological", "cc_trauma",
    "cc_fever_infection", "cc_cardiac_arrest_or_syncope", "cc_hemorrhage"
  ],
  "imputation_training_medians": {
    "temperature": 98.0,
    "heartrate": 89.0,
    "resprate": 18.0,
    "o2sat": 98.0,
    "sbp": 134.0,
    "dbp": 71.0,
    "pain_numeric": 5.0,
    "shock_index": 0.679,
    "pulse_pressure": 57.0,
    "mean_arterial_pressure": 93.0
  },
  "clinical_safety_notice": "High-acuity sensitivity prioritized over accuracy to reduce under-triage in emergency triage.",
  "research_only_disclaimer": "Experimental academic prototype only. Not approved for clinical diagnostics or patient triage."
}
```

---

### 5.3 POST `/predict`
Accepts patient vital signs and presentation notes available at the triage desk and predicts the binary acuity class.

#### Example Request (Emergent ACS Presentation):
```bash
curl -X POST "http://127.0.0.1:8001/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "temperature": 98.6,
       "heartrate": 118.0,
       "resprate": 22.0,
       "o2sat": 94.0,
       "sbp": 105.0,
       "dbp": 68.0,
       "pain": 8,
       "gender": "M",
       "arrival_transport": "AMBULANCE",
       "chiefcomplaint": "Crushing chest pain radiating to jaw and diaphoresis"
     }'
```

#### Example Response (200 OK):
```json
{
  "predicted_class": 1,
  "class_label": "High Acuity (ESI 1-2)",
  "high_acuity_probability": 0.8142,
  "standard_acuity_probability": 0.1858,
  "model_name": "XGBoost",
  "model_version": "1.0.0-mimic-demo",
  "features_used_count": 30,
  "derived_shock_index": 1.124,
  "derived_pulse_pressure": 37.0,
  "derived_mean_arterial_pressure": 80.33,
  "clinical_safety_notice": "Experimental binary triage assessment. Emulates emergency nurse classification; does not replace emergency clinical evaluation.",
  "research_only_warning": "RESEARCH PROTOTYPE ONLY: Not clinically validated. Not for patient diagnosis, bed allocation, or emergency care routing."
}
```

---

## 6. Running Automated Tests

A dedicated suite of 11 tests verifies model loading, endpoint integrity, Celsius conversion, pain string parsing, median imputation, schema range validation, and rejection of leaking fields:

```bash
pytest backend/ml_service/test_ml_service.py -v
```

---

## 7. Medical Safety & Research Limitations

1. **Academic Research Prototype**: This service is developed solely for research within the MediAgent multi-agent framework. It is **NOT** a certified medical device and has **NOT** received FDA/CE clearance.
2. **Never Use in Real Care**: Predictions must never be used for real patient triage, emergency routing, or medical diagnosis.
3. **No Automatic Downgrade**: If an emergency nurse or physician identifies a clinical red flag, the model prediction must never be used to downgrade patient acuity.
4. **Triage Tautology**: The model emulates human triage nurse judgment, rather than predicting an independent downstream outcome.
