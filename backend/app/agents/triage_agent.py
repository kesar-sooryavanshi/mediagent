from typing import Dict, Any, List, Optional
from app.agents.base import BaseAgent

class TriageAgent(BaseAgent):
    """
    Agent B — Triage Support Agent
    Calculates pre-vital and post-vital Emergency Severity Index (ESI) levels (1-5),
    provides rationale based on clinical guidelines, and reports uncertainty.
    """
    def __init__(self):
        super().__init__(
            name="Agent B — Triage Support Agent",
            role_description="Assesses acuity level using ESI 4th edition criteria and clinical rationale."
        )

    def run(self, case_data: Dict[str, Any], retrieved_evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        exec_record = self._create_execution_record("ESI Acuity & Clinical Reasoning Assessment", case_data)

        chief_complaint = (case_data.get("chief_complaint") or "").lower()
        symptoms = (case_data.get("symptoms") or "").lower()
        vitals = case_data.get("vitals") or {}
        
        full_text = f"{chief_complaint} {symptoms}"

        # 1. Pre-vital Assessment (Symptom & History based)
        pre_vital_esi = 3
        pre_vital_rationale = "Patient symptoms suggest moderate acuity requiring evaluation."

        if any(term in full_text for term in ["unresponsive", "cardiac arrest", "apneic", "severe respiratory arrest", "anaphylaxis"]):
            pre_vital_esi = 1
            pre_vital_rationale = "Immediate life-saving resuscitation required."
        elif any(term in full_text for term in ["chest pain", "pressure", "thunderclap", "stroke", "fast positive", "syncope", "severe shortness of breath", "hemorrhage"]):
            pre_vital_esi = 2
            pre_vital_rationale = "High-risk symptom presentation (suspected ACS / stroke / hemodynamic instability)."
        elif any(term in full_text for term in ["simple laceration", "sore throat", "ankle sprain", "medication refill", "mild rash", "earache"]):
            if "laceration" in full_text or "sprain" in full_text:
                pre_vital_esi = 4
                pre_vital_rationale = "Low complexity presentation expected to require 1 resource (e.g. X-ray or suture)."
            else:
                pre_vital_esi = 5
                pre_vital_rationale = "Low complexity presentation expected to require 0 resources."

        # 2. Post-vital Assessment (Incorporating Objective Vital Signs)
        post_vital_esi = pre_vital_esi
        vital_triggers = []

        hr = vitals.get("heart_rate")
        bp_sys = vitals.get("systolic_bp")
        rr = vitals.get("respiratory_rate")
        spo2 = vitals.get("spo2")
        temp = vitals.get("temperature")

        # Check vital sign escalation thresholds (ESI Level 2 vital criteria)
        if spo2 is not None and spo2 < 92.0:
            post_vital_esi = min(post_vital_esi, 2)
            vital_triggers.append(f"Hypoxia: SpO2 {spo2}% < 92%")

        if hr is not None and (hr > 120 or hr < 45):
            post_vital_esi = min(post_vital_esi, 2)
            vital_triggers.append(f"Severe Tachycardia/Bradycardia: HR {hr} bpm")

        if bp_sys is not None and (bp_sys < 90 or bp_sys > 200):
            post_vital_esi = min(post_vital_esi, 2)
            vital_triggers.append(f"Hypotension/Hypertensive Emergency: Systolic BP {bp_sys} mmHg")

        if rr is not None and (rr > 26 or rr < 10):
            post_vital_esi = min(post_vital_esi, 2)
            vital_triggers.append(f"Tachypnea/Bradypnea: RR {rr} breaths/min")

        if temp is not None and temp > 38.5 and hr is not None and hr > 100:
            post_vital_esi = min(post_vital_esi, 2)
            vital_triggers.append(f"Fever with Tachycardia (Possible Sepsis): Temp {temp}°C, HR {hr} bpm")

        # 3. Final ESI Determination & Priority Level
        final_esi = post_vital_esi
        priority_map = {
            1: "EMERGENCY",
            2: "HIGH",
            3: "MEDIUM",
            4: "LOW",
            5: "LOW"
        }
        priority = priority_map.get(final_esi, "MEDIUM")

        # Rationale Construction
        esi_descriptions = {
            1: "ESI Level 1 — Resuscitation: Requires immediate life-saving intervention.",
            2: "ESI Level 2 — Emergent / High-Risk: High-risk presentation, severe pain/distress, or abnormal vital signs requiring rapid evaluation.",
            3: "ESI Level 3 — Urgent: Stable vital signs, requiring 2 or more resources (e.g. labs, IV, imaging).",
            4: "ESI Level 4 — Less Urgent: Stable, single resource required (e.g. simple x-ray or minor procedure).",
            5: "ESI Level 5 — Non-Urgent: Stable, zero resources required (e.g. physical exam only, prescription refill)."
        }

        rationale = f"{esi_descriptions[final_esi]} "
        if vital_triggers:
            rationale += f"Vital signs escalation triggered by: {', '.join(vital_triggers)}. "
        elif pre_vital_rationale:
            rationale += f"Based on symptom history: {pre_vital_rationale}"

        if retrieved_evidence:
            top_source = retrieved_evidence[0].get("source_identifier", "ESI Handbook")
            rationale += f" Supported by retrieved clinical guideline [{top_source}]."

        # 4. Standalone ML Prediction Service Call (Trained XGBoost on MIMIC-IV-ED Demo)
        ml_prediction = self._call_ml_prediction_service(case_data, vitals)

        # Incorporate ML insight into clinical rationale without allowing it to independently override
        if ml_prediction.get("status") == "SUCCESS":
            prob_high_pct = ml_prediction['high_acuity_probability'] * 100.0
            prob_std_pct = ml_prediction['standard_acuity_probability'] * 100.0
            ml_note = (
                f" [ML XGBoost Model]: Predicted {ml_prediction['class_label']} "
                f"(High-Acuity Probability: {prob_high_pct:.1f}%, Standard-Acuity: {prob_std_pct:.1f}%). "
                f"Research prototype; non-prescriptive advisory."
            )
            rationale += ml_note

            # Safety check: If ML predicts High Acuity (Class 1) and rule-based was low acuity (ESI 4 or 5),
            # flag for clinician vigilance, but NEVER downgrade an emergent case (ESI 1 or 2).
            if ml_prediction.get("predicted_class") == 1 and final_esi > 3:
                vital_triggers.append(f"ML Model Precautionary Flag: High Acuity predicted ({prob_high_pct:.1f}%)")
        else:
            err_detail = ml_prediction.get("error", "Service unavailable")
            rationale += f" [ML XGBoost Model]: Prediction status {ml_prediction.get('status')} ({err_detail}). Triage decision rules active."

        # 5. Phase B: Real LLM Clinical Reasoning (never overrides deterministic ESI 1-2 vital triggers)
        from app.core.llm_client import llm_client
        from app.core.prompts import TRIAGE_PROMPT_TEMPLATE
        from app.schemas.agent_io import TriageLLMOutput

        ev_snippets = "; ".join(
            f"[{e.get('source_identifier', 'GUIDELINE')}] {(e.get('content') or '')[:140]}"
            for e in (retrieved_evidence or [])[:3]
        ) or "None retrieved"
        triage_prompt = TRIAGE_PROMPT_TEMPLATE.format(
            chief_complaint=case_data.get("chief_complaint", "Unspecified"),
            symptoms=case_data.get("symptoms", "None"),
            onset_duration=case_data.get("onset_duration", "Unspecified"),
            medical_history=case_data.get("medical_history", "None reported"),
            vitals=vitals or "None recorded",
            ml_summary=ml_prediction.get("class_label") if ml_prediction.get("status") == "SUCCESS" else "Unavailable",
            evidence_summary=ev_snippets,
        )
        llm_out, llm_meta = llm_client.generate_structured(triage_prompt, TriageLLMOutput)
        llm_reasoning = None
        if llm_out is not None:
            # Allow LLM to escalate acuity (lower ESI number), never downgrade emergent deterministic vital triggers
            if not vital_triggers:
                final_esi = min(final_esi, llm_out.proposed_esi) if llm_out.proposed_esi < final_esi else llm_out.proposed_esi
                priority = priority_map.get(final_esi, "MEDIUM")
            llm_reasoning = llm_out.model_dump()
            rationale = f"{rationale} [LLM Clinical Reasoning ({llm_meta.model})]: {llm_out.clinical_reasoning}"

        # Uncertainty Calculation
        has_missing_vitals = not vitals or not any(vitals.values())
        uncertainty_score = 0.35 if has_missing_vitals else 0.10
        if final_esi == 3 and has_missing_vitals:
            uncertainty_score = 0.45

        output_payload = {
            "pre_vital_esi": pre_vital_esi,
            "post_vital_esi": post_vital_esi,
            "recommended_esi": final_esi,
            "priority": priority,
            "rationale": rationale,
            "vital_triggers": vital_triggers,
            "uncertainty_score": round(uncertainty_score, 2),
            "confidence_score": round(1.0 - uncertainty_score, 2),
            "ml_model_prediction": ml_prediction,
            "llm_reasoning": llm_reasoning,
            "llm_telemetry": llm_meta.model_dump(),
        }

        return self._finalize_execution_record(exec_record, output_payload, confidence_score=1.0 - uncertainty_score)

    def _call_ml_prediction_service(self, case_data: Dict[str, Any], vitals: Dict[str, Any]) -> Dict[str, Any]:
        """
        Connects to the standalone FastAPI prediction service at settings.ML_SERVICE_URL
        using the verified 30-feature XGBoost model.
        Never fabricates predictions if the service fails or times out.
        """
        import requests
        from app.core.config import settings

        endpoint = f"{settings.ML_SERVICE_URL}/predict"

        ml_payload = {
            "temperature": vitals.get("temperature"),
            "heartrate": vitals.get("heart_rate") or vitals.get("heartrate"),
            "resprate": vitals.get("respiratory_rate") or vitals.get("resprate"),
            "o2sat": vitals.get("spo2") or vitals.get("o2sat"),
            "sbp": vitals.get("systolic_bp") or vitals.get("sbp"),
            "dbp": vitals.get("diastolic_bp") or vitals.get("dbp"),
            "pain": vitals.get("pain") if vitals.get("pain") is not None else case_data.get("severity"),
            "gender": case_data.get("patient_gender") or case_data.get("gender"),
            "arrival_transport": case_data.get("arrival_transport") or "UNKNOWN",
            "chiefcomplaint": case_data.get("chief_complaint") or ""
        }

        try:
            resp = requests.post(
                endpoint,
                json=ml_payload,
                timeout=settings.ML_SERVICE_TIMEOUT_SECONDS
            )

            if resp.status_code == 200:
                data = resp.json()
                return {
                    "status": "SUCCESS",
                    "predicted_class": data["predicted_class"],
                    "class_label": data["class_label"],
                    "high_acuity_probability": data["high_acuity_probability"],
                    "standard_acuity_probability": data["standard_acuity_probability"],
                    "model_name": data.get("model_name", "XGBoost"),
                    "model_version": data.get("model_version", "1.0.0-mimic-demo"),
                    "features_used_count": data.get("features_used_count", 30),
                    "derived_shock_index": data.get("derived_shock_index"),
                    "derived_pulse_pressure": data.get("derived_pulse_pressure"),
                    "derived_mean_arterial_pressure": data.get("derived_mean_arterial_pressure"),
                    "binary_definition": "Class 1: High Acuity (ESI 1–2) | Class 0: Standard/Lower Acuity (ESI 3–4)",
                    "clinical_safety_notice": data.get("clinical_safety_notice", "Advisory ML prediction."),
                    "research_only_warning": data.get("research_only_warning", "RESEARCH PROTOTYPE ONLY")
                }
            else:
                return {
                    "status": "ERROR",
                    "model_name": "XGBoost",
                    "model_version": "1.0.0-mimic-demo",
                    "error": f"ML Service returned HTTP {resp.status_code}: {resp.text}",
                    "clinical_safety_notice": "ML inference returned an error. Rule-based clinical triage guidelines applied.",
                    "research_only_warning": "RESEARCH PROTOTYPE ONLY"
                }

        except requests.exceptions.Timeout:
            return {
                "status": "TIMEOUT",
                "model_name": "XGBoost",
                "model_version": "1.0.0-mimic-demo",
                "error": f"ML prediction service timed out after {settings.ML_SERVICE_TIMEOUT_SECONDS}s.",
                "clinical_safety_notice": "Service timeout. Rule-based clinical triage guidelines applied.",
                "research_only_warning": "RESEARCH PROTOTYPE ONLY: ML service unreachable."
            }
        except requests.exceptions.ConnectionError:
            return {
                "status": "UNAVAILABLE",
                "model_name": "XGBoost",
                "model_version": "1.0.0-mimic-demo",
                "error": f"ML prediction service unreachable at {settings.ML_SERVICE_URL}.",
                "clinical_safety_notice": "Service unavailable. Rule-based clinical triage guidelines applied.",
                "research_only_warning": "RESEARCH PROTOTYPE ONLY: Start ML service on port 8001 via run_ml_service.bat."
            }
        except Exception as ex:
            return {
                "status": "FAILED",
                "model_name": "XGBoost",
                "model_version": "1.0.0-mimic-demo",
                "error": f"Unexpected error communicating with ML service: {str(ex)}",
                "clinical_safety_notice": "Unexpected communication failure. Rule-based clinical triage guidelines applied.",
                "research_only_warning": "RESEARCH PROTOTYPE ONLY"
            }
