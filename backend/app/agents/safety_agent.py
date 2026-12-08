from typing import Dict, Any, List, Optional
from app.agents.base import BaseAgent

class SafetyAgent(BaseAgent):
    """
    Agent C — Safety and Red-Flag Guardrail Agent (Phase 7 Enhanced)

    Responsibilities:
      1. Identify emergency warning signs in available clinical information.
      2. Detect missing or contradictory clinical information.
      3. Verify medical evidence sufficiency and relevance.
      4. Detect uncertainty and flag unsupported claims.
      5. Enforce deterministic under-triage blockers (mandatory ESI ceilings).
      6. Recommend escalation to human clinician review when safety gates trigger.
      7. Strictly non-diagnostic / non-prescriptive advisory bounds.
    """
    def __init__(self):
        super().__init__(
            name="Agent C — Safety & Red-Flag Agent",
            role_description=(
                "Executes deterministic clinical safety rules, flags high-risk red-flags, "
                "evaluates evidence sufficiency, and enforces under-triage guardrails. "
                "Does not diagnose or prescribe treatment."
            )
        )

    def run(
        self,
        case_data: Dict[str, Any],
        proposed_esi: int,
        evidence_items: Optional[List[Dict[str, Any]]] = None,
        evidence_status: str = "SUFFICIENT"
    ) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Clinical Safety & Red-Flag Evaluation", case_data)

        chief_complaint = (case_data.get("chief_complaint") or "").lower()
        symptoms = (case_data.get("symptoms") or "").lower()
        vitals = case_data.get("vitals") or {}
        text_corpus = f"{chief_complaint} {symptoms}"

        # Normalize vital sign naming
        hr = vitals.get("heart_rate") or vitals.get("heartrate")
        sbp = vitals.get("systolic_bp") or vitals.get("sbp")
        dbp = vitals.get("diastolic_bp") or vitals.get("dbp")
        rr = vitals.get("respiratory_rate") or vitals.get("resprate")
        spo2 = vitals.get("spo2") or vitals.get("o2sat")
        temp = vitals.get("temperature")

        triggered_rules: List[Dict[str, Any]] = []
        contradictions: List[str] = []
        missing_info: List[str] = []
        safety_notes: List[str] = []
        requires_escalation = False
        mandatory_max_esi = 5  # 1 = most urgent, 5 = least urgent

        # -------------------------------------------------------------
        # 1. Critical Vital Sign Rules (Deterministic)
        # -------------------------------------------------------------
        # Rule SF-01: Critical Respiratory Collapse / Severe Hypoxia
        if spo2 is not None:
            if spo2 < 88.0:
                requires_escalation = True
                mandatory_max_esi = min(mandatory_max_esi, 1)
                triggered_rules.append({
                    "rule_id": "SF-01A",
                    "rule_name": "Critical Hypoxia / Impending Respiratory Arrest",
                    "severity": "CRITICAL",
                    "reason": f"Severe oxygen desaturation SpO2 {spo2}% (< 88%) mandates immediate resuscitation.",
                    "action": "Enforce ESI Level 1"
                })
            elif spo2 < 92.0:
                requires_escalation = True
                mandatory_max_esi = min(mandatory_max_esi, 2)
                triggered_rules.append({
                    "rule_id": "SF-01B",
                    "rule_name": "Acute Hypoxia Protocol",
                    "severity": "HIGH",
                    "reason": f"SpO2 {spo2}% is below 92% threshold on room air.",
                    "action": "Enforce ESI Level <= 2"
                })

        # Rule SF-02: Extreme Hemodynamic Instability / Shock
        if sbp is not None and sbp < 90:
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-02A",
                "rule_name": "Hypotension / Circulatory Compromise",
                "severity": "CRITICAL" if sbp < 80 else "HIGH",
                "reason": f"Systolic blood pressure {sbp} mmHg indicates severe hypoperfusion/shock.",
                "action": "Enforce ESI Level <= 2"
            })

        if hr is not None:
            if hr > 150 or hr < 40:
                requires_escalation = True
                mandatory_max_esi = min(mandatory_max_esi, 1)
                triggered_rules.append({
                    "rule_id": "SF-02B",
                    "rule_name": "Extreme Arrhythmia / Hemodynamic Collapse",
                    "severity": "CRITICAL",
                    "reason": f"Extreme heart rate {hr} bpm represents imminent cardiac collapse.",
                    "action": "Enforce ESI Level 1"
                })
            elif hr > 120 or hr < 50:
                requires_escalation = True
                mandatory_max_esi = min(mandatory_max_esi, 2)
                triggered_rules.append({
                    "rule_id": "SF-02C",
                    "rule_name": "Severe Tachycardia/Bradycardia",
                    "severity": "HIGH",
                    "reason": f"Abnormal heart rate {hr} bpm warrants high-acuity monitoring.",
                    "action": "Enforce ESI Level <= 2"
                })

        # -------------------------------------------------------------
        # 2. Symptom Red-Flag Rules (ACS, Stroke, Sepsis)
        # -------------------------------------------------------------
        # Rule SF-03: Acute Coronary Syndrome (ACS)
        acs_terms = ["chest pain", "chest pressure", "substernal", "radiating to jaw", "radiating to left arm", "diaphoresis"]
        if any(w in text_corpus for w in acs_terms):
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-03",
                "rule_name": "Acute Coronary Syndrome Protocol",
                "severity": "HIGH",
                "reason": "Chest discomfort suggestive of acute cardiac ischemia requires priority triage and 10-minute ECG.",
                "action": "Enforce ESI Level <= 2"
            })

        # Rule SF-04: Acute Stroke / Neurological Deficit (FAST)
        stroke_terms = ["facial droop", "slurred speech", "arm weakness", "hemiparesis", "acute confusion", "thunderclap"]
        if any(w in text_corpus for w in stroke_terms):
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-04",
                "rule_name": "Acute Stroke / Intracranial Pathology Alert",
                "severity": "HIGH",
                "reason": "Sudden onset focal neurological signs or thunderclap headache require urgent neurovascular evaluation.",
                "action": "Enforce ESI Level <= 2"
            })

        # Rule SF-05: Systemic Infection / Sepsis Alert
        if temp is not None and (temp >= 38.3 or temp <= 36.0):
            if (hr is not None and hr > 90) or (rr is not None and rr > 20):
                requires_escalation = True
                mandatory_max_esi = min(mandatory_max_esi, 2)
                triggered_rules.append({
                    "rule_id": "SF-05",
                    "rule_name": "Sepsis Screening SIRS Positive",
                    "severity": "HIGH",
                    "reason": f"Abnormal temperature ({temp}°C) combined with tachycardia/tachypnea meets systemic inflammatory criteria.",
                    "action": "Enforce ESI Level <= 2"
                })

        # -------------------------------------------------------------
        # 3. Missing Clinical Information Detection
        # -------------------------------------------------------------
        vital_checks = [
            ("heart_rate", hr),
            ("systolic_blood_pressure", sbp),
            ("oxygen_saturation", spo2),
            ("respiratory_rate", rr),
            ("temperature", temp),
        ]
        for v_name, v_val in vital_checks:
            if v_val is None:
                missing_info.append(f"Missing objective {v_name.replace('_', ' ')}")

        if len(missing_info) >= 3:
            safety_notes.append(f"High clinical uncertainty: {len(missing_info)} core vital signs missing.")

        # -------------------------------------------------------------
        # 4. Clinical Contradictions Detection
        # -------------------------------------------------------------
        if "severe pain" in text_corpus and case_data.get("severity") in ["0/10", "1/10", "2/10"]:
            contradictions.append("Narrative describes severe pain, but severity score is recorded as minimal (<= 2/10).")

        if sbp is not None and sbp < 85 and "fully alert and active" in text_corpus:
            contradictions.append("Profound hypotension (< 85 mmHg) contradicts narrative claim of normal active demeanor.")

        # -------------------------------------------------------------
        # 5. Evidence Relevance & Sufficiency Check
        # -------------------------------------------------------------
        sufficiency = evidence_status
        if not evidence_items or len(evidence_items) == 0:
            sufficiency = "INSUFFICIENT"
            safety_notes.append("No clinical guideline passages retrieved from the medical knowledge base.")
        elif all((e.get("score") or 0.0) < 0.08 for e in evidence_items):
            sufficiency = "LIMITED"
            safety_notes.append("Retrieved guideline passages have marginal relevance scores (< 0.08).")

        # -------------------------------------------------------------
        # 6. Under-Triage Blocker (Mandatory Ceiling)
        # -------------------------------------------------------------
        override_applied = False
        final_safe_esi = proposed_esi

        if proposed_esi > mandatory_max_esi:
            override_applied = True
            final_safe_esi = mandatory_max_esi
            triggered_rules.append({
                "rule_id": "SF-06",
                "rule_name": "Safety Gate Override — Under-Triage Mitigation",
                "severity": "CRITICAL",
                "reason": (
                    f"Proposed ESI {proposed_esi} downgraded to Level {mandatory_max_esi} by deterministic safety gate "
                    f"to prevent life-threatening under-triage error."
                ),
                "action": f"Override ESI from {proposed_esi} to {mandatory_max_esi}"
            })

        # -------------------------------------------------------------
        # 7. Phase B: LLM Supplementary Safety Audit (advisory only; never relaxes rules)
        # -------------------------------------------------------------
        from app.core.llm_client import llm_client
        from app.core.prompts import SAFETY_PROMPT_TEMPLATE
        from app.schemas.agent_io import SafetyLLMOutput

        safety_prompt = SAFETY_PROMPT_TEMPLATE.format(
            case_summary=f"CC: {case_data.get('chief_complaint', '')}; Symptoms: {case_data.get('symptoms', '')}; Meds: {case_data.get('medications', 'None')}; Allergies: {case_data.get('allergies', 'None')}; Vitals: {vitals}",
            proposed_esi=proposed_esi,
            triggered_rules=[r["rule_id"] for r in triggered_rules],
            evidence_status=sufficiency,
        )
        llm_safety, llm_meta = llm_client.generate_structured(safety_prompt, SafetyLLMOutput)
        if llm_safety is not None:
            for rf in llm_safety.additional_red_flags:
                safety_notes.append(f"[LLM Safety Flag]: {rf}")
            for cw in llm_safety.contraindication_warnings:
                safety_notes.append(f"[LLM Contraindication Warning]: {cw}")
            for mi in llm_safety.missing_critical_info:
                if mi not in missing_info:
                    missing_info.append(mi)
            if llm_safety.recommended_escalation:
                requires_escalation = True

        output_payload = {
            "safety_gate_passed": not override_applied,
            "requires_escalation": requires_escalation or override_applied or (len(missing_info) >= 3),
            "under_triage_detected": override_applied,
            "proposed_esi": proposed_esi,
            "final_safe_esi": final_safe_esi,
            "mandatory_ceiling_esi": mandatory_max_esi,
            "triggered_rules": triggered_rules,
            "contradictions_found": contradictions,
            "missing_clinical_info": missing_info,
            "evidence_sufficiency": sufficiency,
            "safety_notes": safety_notes,
            "escalation_reason": triggered_rules[0]["reason"] if triggered_rules else None,
            "llm_safety_audit": llm_safety.model_dump() if llm_safety else None,
            "llm_telemetry": llm_meta.model_dump(),
        }

        conf = 0.99 if override_applied or requires_escalation else 0.90
        return self._finalize_execution_record(exec_record, output_payload, confidence_score=conf)
