"""
Inference Preprocessor and Predictor for MediAgent ML Service
Location: backend/ml_service/predictor.py
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from backend.ml_service.schemas import TriagePredictionRequest, TriagePredictionResponse
from backend.ml_service.model_loader import model_loader


class TriagePredictor:
    """
    Transforms raw triage requests using the exact training transformations,
    constructs the 30-feature vector in identical order, and generates predictions.
    """

    def __init__(self, loader=model_loader):
        self.loader = loader

    def preprocess_encounter(self, req: TriagePredictionRequest) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Applies verified Phase 2 preprocessing rules deterministically.
        """
        imputation_medians = self.loader.imputation_medians
        feature_order = self.loader.feature_order

        # 1. Temperature Normalization
        temp = req.temperature
        temp_na = 1 if temp is None else 0
        if temp is not None:
            if temp < 50.0:
                # Celsius to Fahrenheit conversion
                temp = round((temp * 9.0 / 5.0) + 32.0, 2)
            elif temp < 85.0 or temp > 110.0:
                # Extreme non-physiological outlier
                temp = None
                temp_na = 1

        # 2. Heart Rate & Respiratory Rate
        hr = req.heartrate
        hr_na = 1 if hr is None else 0
        if hr is not None and (hr < 25.0 or hr > 250.0):
            hr = None
            hr_na = 1

        rr = req.resprate
        rr_na = 1 if rr is None else 0
        if rr is not None and (rr < 4.0 or rr > 60.0):
            rr = None
            rr_na = 1

        # 3. Oxygen Saturation
        o2 = req.o2sat
        o2_na = 1 if o2 is None else 0
        if o2 is not None and (o2 < 50.0 or o2 > 100.0):
            o2 = None
            o2_na = 1

        # 4. Blood Pressure Sanitization
        sbp = req.sbp
        sbp_na = 1 if sbp is None else 0
        dbp = req.dbp
        dbp_na = 1 if dbp is None else 0

        if sbp is not None and (sbp < 40.0 or sbp > 280.0):
            sbp = None
            sbp_na = 1

        if dbp is not None and (dbp < 25.0 or dbp > 180.0):
            dbp = None
            dbp_na = 1

        if sbp is not None and dbp is not None and sbp <= dbp:
            dbp = None
            dbp_na = 1

        # 5. Pain Score Parsing
        pain_raw = req.pain
        pain_numeric = None
        pain_unable = 0
        pain_na = 0

        if pain_raw is None:
            pain_na = 1
        else:
            p_str = str(pain_raw).strip().lower()
            if any(kw in p_str for kw in ["unable", "critical", "ett", "ua", "uta", "intubated"]):
                pain_unable = 1
            elif p_str in ["o", "zero", "none"]:
                pain_numeric = 0.0
            else:
                match = re.search(r"\d+", p_str)
                if match:
                    val = float(match.group())
                    pain_numeric = min(val, 10.0)
                else:
                    pain_na = 1

        # 6. Derived Physiological Indicators
        # Shock Index = HR / SBP
        if hr is not None and sbp is not None and sbp > 0:
            shock_index = round(hr / max(sbp, 1.0), 3)
        else:
            shock_index = None

        shock_index_elevated = 1 if (shock_index is not None and shock_index > 0.9) else 0

        # Pulse Pressure = SBP - DBP
        if sbp is not None and dbp is not None:
            pulse_pressure = round(sbp - dbp, 2)
        else:
            pulse_pressure = None

        # Mean Arterial Pressure = DBP + (SBP - DBP) / 3
        if sbp is not None and dbp is not None:
            mean_arterial_pressure = round(dbp + (sbp - dbp) / 3.0, 2)
        else:
            mean_arterial_pressure = None

        # 7. Demographics & Presentation Mode
        g_str = (req.gender or "").strip().lower()
        gender_male = 1 if (g_str.startswith("m") or g_str == "male") else 0

        arr_str = (req.arrival_transport or "").strip().upper()
        arrival_ambulance = 1 if "AMBULANCE" in arr_str else 0

        # 8. Chief Complaint Clinical Categories
        cc_raw = (req.chiefcomplaint or "").strip().lower()
        cc_chest_pain = 1 if any(t in cc_raw for t in ["chest pain", "cp", "pressure", "angina", "cardiac"]) else 0
        cc_shortness_of_breath = 1 if any(t in cc_raw for t in ["dyspnea", "sob", "shortness of breath", "breath", "hypoxia", "wheezing"]) else 0
        cc_abdominal_pain = 1 if any(t in cc_raw for t in ["abd", "abdominal", "epigastric", "stomach", "flank", "n/v", "vomiting", "nausea"]) else 0
        cc_altered_mental = 1 if any(t in cc_raw for t in ["altered", "confusion", "unresponsive", "lethargic", "ams", "hallucination", "psych"]) else 0
        cc_neurological = 1 if any(t in cc_raw for t in ["facial droop", "stroke", "numbness", "weakness", "headache", "dizziness", "seizure"]) else 0
        cc_trauma = 1 if any(t in cc_raw for t in ["trauma", "fall", "mvc", "accident", "mva", "fracture", "injury", "sw", "stab", "laceration"]) else 0
        cc_fever_infection = 1 if any(t in cc_raw for t in ["fever", "chills", "cough", "infection", "septic", "uti", "cellulitis"]) else 0
        cc_cardiac_arrest_or_syncope = 1 if any(t in cc_raw for t in ["arrest", "syncope", "pass out", "collapse", "hypotension"]) else 0
        cc_hemorrhage = 1 if any(t in cc_raw for t in ["bleed", "hemorrhage", "brbpr", "hematemesis", "melena", "gi bleed"]) else 0

        # 9. Assemble Raw Feature Dict
        raw_feat_dict = {
            "temperature": temp,
            "heartrate": hr,
            "resprate": rr,
            "o2sat": o2,
            "sbp": sbp,
            "dbp": dbp,
            "pain_numeric": pain_numeric,
            "shock_index": shock_index,
            "pulse_pressure": pulse_pressure,
            "mean_arterial_pressure": mean_arterial_pressure,
            "shock_index_elevated": shock_index_elevated,
            "temperature_na": temp_na,
            "heartrate_na": hr_na,
            "resprate_na": rr_na,
            "o2sat_na": o2_na,
            "sbp_na": sbp_na,
            "dbp_na": dbp_na,
            "pain_na": pain_na,
            "pain_unable_to_assess": pain_unable,
            "gender_male": gender_male,
            "arrival_ambulance": arrival_ambulance,
            "cc_chest_pain": cc_chest_pain,
            "cc_shortness_of_breath": cc_shortness_of_breath,
            "cc_abdominal_pain": cc_abdominal_pain,
            "cc_altered_mental": cc_altered_mental,
            "cc_neurological": cc_neurological,
            "cc_trauma": cc_trauma,
            "cc_fever_infection": cc_fever_infection,
            "cc_cardiac_arrest_or_syncope": cc_cardiac_arrest_or_syncope,
            "cc_hemorrhage": cc_hemorrhage
        }

        # 10. Impute NaNs with Train Medians
        imputed_feat_dict = {}
        for col in feature_order:
            val = raw_feat_dict.get(col)
            if val is None or pd.isna(val):
                imputed_val = imputation_medians.get(col, 0.0)
                imputed_feat_dict[col] = float(imputed_val)
            else:
                imputed_feat_dict[col] = float(val)

        # 11. Construct DataFrame with exact column order
        df = pd.DataFrame([imputed_feat_dict])[feature_order]

        derived_metrics = {
            "shock_index": shock_index if shock_index is not None else imputation_medians.get("shock_index"),
            "pulse_pressure": pulse_pressure if pulse_pressure is not None else imputation_medians.get("pulse_pressure"),
            "mean_arterial_pressure": mean_arterial_pressure if mean_arterial_pressure is not None else imputation_medians.get("mean_arterial_pressure")
        }
        return df, derived_metrics

    def predict(self, req: TriagePredictionRequest) -> TriagePredictionResponse:
        """
        Executes end-to-end inference for a triage request.
        """
        if not self.loader.is_loaded:
            raise RuntimeError(f"Model is not loaded. Details: {self.loader.load_error}")

        df_input, derived_metrics = self.preprocess_encounter(req)

        # Model Inference
        pred_class = int(self.loader.model.predict(df_input)[0])
        probabilities = self.loader.model.predict_proba(df_input)[0]

        prob_standard = round(float(probabilities[0]), 4)
        prob_high = round(float(probabilities[1]), 4)

        class_label = "High Acuity (ESI 1-2)" if pred_class == 1 else "Standard Acuity (ESI 3-4)"

        return TriagePredictionResponse(
            predicted_class=pred_class,
            class_label=class_label,
            high_acuity_probability=prob_high,
            standard_acuity_probability=prob_standard,
            model_name=self.loader.metadata.get("selected_candidate_model", "XGBoost"),
            model_version="1.0.0-mimic-demo",
            features_used_count=len(self.loader.feature_order),
            derived_shock_index=derived_metrics["shock_index"],
            derived_pulse_pressure=derived_metrics["pulse_pressure"],
            derived_mean_arterial_pressure=derived_metrics["mean_arterial_pressure"],
            clinical_safety_notice="Experimental binary triage assessment. Emulates emergency nurse classification; does not replace emergency clinical evaluation.",
            research_only_warning="RESEARCH PROTOTYPE ONLY: Not clinically validated. Not for patient diagnosis, bed allocation, or emergency care routing."
        )


# Global predictor instance
triage_predictor = TriagePredictor()
