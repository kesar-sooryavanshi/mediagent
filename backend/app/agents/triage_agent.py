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
            "confidence_score": round(1.0 - uncertainty_score, 2)
        }

        return self._finalize_execution_record(exec_record, output_payload, confidence_score=1.0 - uncertainty_score)
