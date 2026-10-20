import re
from typing import Dict, Any, List
from app.agents.base import BaseAgent

class IntakeAgent(BaseAgent):
    """
    Agent A — Intake and Information Extraction Agent
    Structured extraction using OLDCARTS framework, missing fields detection,
    and emergency warning sign identification.
    """
    def __init__(self):
        super().__init__(
            name="Agent A — Intake & Information Extraction Agent",
            role_description="Extracts structured clinical facts from raw patient intake text and flags missing critical information."
        )

    def run(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Schema Extraction & OLDCARTS Analysis", case_data)
        
        chief_complaint = case_data.get("chief_complaint", "")
        symptoms = case_data.get("symptoms", "")
        vitals = case_data.get("vitals") or {}
        history = case_data.get("medical_history", "")
        meds = case_data.get("medications", "")
        allergies = case_data.get("allergies", "")

        text_corpus = f"{chief_complaint} {symptoms}".lower()

        # 1. Structured Fact Extraction (OLDCARTS)
        onset = case_data.get("onset_duration") or ("Extracted from text" if "ago" in text_corpus or "started" in text_corpus else "Unspecified")
        location = "Substernal/Chest" if "chest" in text_corpus else ("Head/Neurological" if "head" in text_corpus or "dizzy" in text_corpus else "General/Unspecified")
        duration = case_data.get("onset_duration") or "Unspecified"
        character = "Pressure/Tightness" if ("pressure" in text_corpus or "tight" in text_corpus) else ("Sharp/Stabbing" if "sharp" in text_corpus else "Aching/Unspecified")
        aggravating = "Exertion/Movement" if ("exertion" in text_corpus or "walking" in text_corpus) else "Unspecified"
        relieving = "Rest" if "rest" in text_corpus else "None reported"
        temporal = case_data.get("symptom_progression") or "Constant / Worsening"
        severity = case_data.get("severity") or ("High" if "severe" in text_corpus or "8/10" in text_corpus or "9/10" in text_corpus or "10/10" in text_corpus else "Moderate")

        extracted_facts = {
            "onset": onset,
            "location": location,
            "duration": duration,
            "character": character,
            "aggravating_factors": aggravating,
            "relieving_factors": relieving,
            "temporal_pattern": temporal,
            "severity": severity,
            "medical_history": history or "None reported",
            "current_medications": meds or "None reported",
            "known_allergies": allergies or "No known drug allergies (NKDA)"
        }

        # 2. Missing Facts Detection
        missing_facts: List[str] = []
        if not vitals or not any(vitals.values()):
            missing_facts.append("Complete Vital Signs (HR, BP, SpO2, Temp, RR)")
        else:
            if not vitals.get("spo2"):
                missing_facts.append("Oxygen Saturation (SpO2)")
            if not vitals.get("heart_rate"):
                missing_facts.append("Heart Rate (HR)")
            if not vitals.get("systolic_bp"):
                missing_facts.append("Blood Pressure (BP)")
            if not vitals.get("temperature"):
                missing_facts.append("Body Temperature")

        if not case_data.get("onset_duration"):
            missing_facts.append("Exact Onset Time / Duration")
        if not case_data.get("medical_history"):
            missing_facts.append("Prior Medical History / Cardiovascular Risk Factors")

        # 3. Recommended Follow-up Questions
        follow_up_questions = []
        if "chest" in text_corpus:
            follow_up_questions.append("Does the chest pain radiate to your arm, neck, jaw, or back?")
            follow_up_questions.append("Are you experiencing shortness of breath, nausea, or sweating?")
        if "headache" in text_corpus or "head" in text_corpus:
            follow_up_questions.append("Was the onset of the headache sudden ('thunderclap') or gradual?")
            follow_up_questions.append("Do you have neck stiffness, visual changes, or weakness?")
        if not vitals.get("spo2"):
            follow_up_questions.append("Request pulse oximetry reading immediately.")

        # 4. Emergency Warning Signs Check
        emergency_warning_signs = []
        if any(w in text_corpus for w in ["unresponsive", "cardiac arrest", "not breathing", "cyanosis", "blue lips"]):
            emergency_warning_signs.append("CRITICAL: Airway / Breathing / Circulation failure risk")
        if any(w in text_corpus for w in ["severe chest pain", "crushing chest", "radiating to jaw", "thunderclap headache"]):
            emergency_warning_signs.append("HIGH-RISK: Possible Acute Coronary Syndrome or Aneurysm")

        output_payload = {
            "extracted_facts": extracted_facts,
            "missing_facts": missing_facts,
            "follow_up_questions": follow_up_questions,
            "emergency_warning_signs": emergency_warning_signs,
            "requires_urgent_vital_checks": len(missing_facts) > 0 and len(emergency_warning_signs) > 0
        }

        return self._finalize_execution_record(exec_record, output_payload, confidence_score=0.95)
