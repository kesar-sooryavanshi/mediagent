from typing import Dict, Any, List
from app.agents.base import BaseAgent

class ReportAgent(BaseAgent):
    """
    Agent F — Clinical Report Generation Agent
    Synthesizes facts, vitals, triage recommendations, safety findings, and verified citations
    into a structured clinical report draft.
    """
    def __init__(self):
        super().__init__(
            name="Agent F — Clinical Report Generation Agent",
            role_description="Generates an evidence-grounded structured report draft with traceable citations and clinical decision support compliance."
        )

    def run(
        self,
        case_data: Dict[str, Any],
        intake_output: Dict[str, Any],
        triage_output: Dict[str, Any],
        safety_output: Dict[str, Any],
        critic_output: Dict[str, Any],
        evidence_items: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Evidence-Grounded Report Draft Generation", case_data)

        case_number = case_data.get("case_number", "CASE-INCOMING")
        chief_complaint = case_data.get("chief_complaint", "")
        symptoms = case_data.get("symptoms", "")
        vitals = case_data.get("vitals") or {}
        
        final_esi = safety_output.get("final_safe_esi", triage_output.get("recommended_esi", 3))
        priority = triage_output.get("priority", "MEDIUM")
        
        esi_titles = {
            1: "ESI Level 1 — Immediate Resuscitation",
            2: "ESI Level 2 — Emergent / High Risk",
            3: "ESI Level 3 — Urgent (2+ Resources)",
            4: "ESI Level 4 — Less Urgent (1 Resource)",
            5: "ESI Level 5 — Non-Urgent (0 Resources)"
        }
        triage_recommendation = esi_titles.get(final_esi, f"ESI Level {final_esi}")

        # Construct Report Summary
        summary = (
            f"Case {case_number} presenting with chief complaint: '{chief_complaint}'. "
            f"Symptom evaluation indicates {symptoms}. "
            f"Clinical AI triage evaluation assigns {triage_recommendation} with priority '{priority}'."
        )

        # Construct Vitals Summary String
        vitals_parts = []
        if vitals.get("heart_rate"):
            vitals_parts.append(f"HR: {vitals['heart_rate']} bpm")
        if vitals.get("systolic_bp") and vitals.get("diastolic_bp"):
            vitals_parts.append(f"BP: {vitals['systolic_bp']}/{vitals['diastolic_bp']} mmHg")
        if vitals.get("spo2"):
            vitals_parts.append(f"SpO2: {vitals['spo2']}%")
        if vitals.get("temperature"):
            vitals_parts.append(f"Temp: {vitals['temperature']}°C")
        if vitals.get("respiratory_rate"):
            vitals_parts.append(f"RR: {vitals['respiratory_rate']} rpm")
        
        vitals_summary = ", ".join(vitals_parts) if vitals_parts else "No vital signs recorded at intake."

        # Rationale Assembly
        base_rationale = triage_output.get("rationale", "")
        safety_notes = safety_output.get("escalation_reason", "")
        rationale = f"{base_rationale}\n\nSafety Check Status: {safety_notes}"

        # Citations Assembly
        citations = critic_output.get("audited_claims", [])

        # Report Payload
        report_payload = {
            "title": f"Clinical Triage & Decision-Support Report — {case_number}",
            "summary": summary,
            "patient_reported_symptoms": symptoms,
            "vitals_summary": vitals_summary,
            "missing_information": intake_output.get("missing_facts", []),
            "triage_recommendation": triage_recommendation,
            "esi_level": final_esi,
            "rationale": rationale,
            "evidence_citations": citations,
            "safety_findings": safety_output.get("triggered_rules", []),
            "verification_status": critic_output.get("verification_status", "VERIFIED"),
            "review_status": "AWAITING_REVIEW",
            "disclaimer": "CLINICAL DECISION SUPPORT SYSTEM — LICENSED CLINICIAN VERIFICATION & SIGN-OFF REQUIRED"
        }

        return self._finalize_execution_record(exec_record, report_payload, confidence_score=0.95)
