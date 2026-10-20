from typing import Dict, Any, List
from app.agents.base import BaseAgent

class SafetyAgent(BaseAgent):
    """
    Agent C — Safety and Red-Flag Agent
    Deterministic safety rules that operate independently of LLM outputs.
    Evaluates acute emergency indicators, conservative escalation, and safety gates.
    """
    def __init__(self):
        super().__init__(
            name="Agent C — Safety & Red-Flag Agent",
            role_description="Executes deterministic clinical safety checks, flags emergency red-flags, and enforces safety gates."
        )

    def run(self, case_data: Dict[str, Any], proposed_esi: int) -> Dict[str, Any]:
        exec_record = self._create_execution_record("Deterministic Safety Rules & Escalation Check", case_data)

        chief_complaint = (case_data.get("chief_complaint") or "").lower()
        symptoms = (case_data.get("symptoms") or "").lower()
        vitals = case_data.get("vitals") or {}
        text_corpus = f"{chief_complaint} {symptoms}"

        triggered_rules: List[Dict[str, Any]] = []
        requires_escalation = False
        mandatory_max_esi = 5  # No restriction by default (1 = most urgent)

        # Rule SF-01: Acute Coronary Syndrome (ACS) / Chest Pain
        if any(w in text_corpus for w in ["chest pain", "chest pressure", "tightness in chest", "substernal pain"]):
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-01",
                "rule_name": "Acute Chest Pain / Potential ACS Protocol",
                "severity": "HIGH",
                "reason": "Chest pain or pressure presentation requires rapid triage and ECG within 10 mins.",
                "action": "Enforce ESI Level <= 2"
            })

        # Rule SF-02: Severe Hypoxia
        spo2 = vitals.get("spo2")
        if spo2 is not None and spo2 < 92.0:
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-02",
                "rule_name": "Severe Hypoxia Warning",
                "severity": "CRITICAL" if spo2 < 88.0 else "HIGH",
                "reason": f"Oxygen saturation SpO2 {spo2}% is below critical threshold 92%.",
                "action": "Enforce ESI Level <= 2 (or Level 1 if in respiratory collapse)"
            })

        # Rule SF-03: Hemodynamic Instability
        hr = vitals.get("heart_rate")
        bp_sys = vitals.get("systolic_bp")
        if (hr is not None and (hr > 130 or hr < 40)) or (bp_sys is not None and bp_sys < 90):
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-03",
                "rule_name": "Hemodynamic Instability",
                "severity": "HIGH",
                "reason": f"Abnormal vital parameters: HR={hr} bpm, Systolic BP={bp_sys} mmHg.",
                "action": "Enforce ESI Level <= 2"
            })

        # Rule SF-04: Acute Neurological Deficit / Stroke / Syncope
        if any(w in text_corpus for w in ["syncope", "fainted", "passed out", "slurred speech", "facial droop", "arm weakness", "thunderclap"]):
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-04",
                "rule_name": "Acute Neurological / Stroke / Syncope Flag",
                "severity": "HIGH",
                "reason": "Neurological deficits or syncope carry significant risk of intracranial pathology or arrhythmia.",
                "action": "Enforce ESI Level <= 2"
            })

        # Rule SF-05: High Fever in Vulnerable / Potential Sepsis
        temp = vitals.get("temperature")
        if temp is not None and temp >= 38.5 and hr is not None and hr > 100:
            requires_escalation = True
            mandatory_max_esi = min(mandatory_max_esi, 2)
            triggered_rules.append({
                "rule_id": "SF-05",
                "rule_name": "Sepsis Alert Criteria",
                "severity": "HIGH",
                "reason": f"Elevated temperature {temp}°C with tachycardia HR {hr} bpm meets systemic infection warning.",
                "action": "Enforce ESI Level <= 2"
            })

        # Check if proposed ESI is unsafe (e.g. proposed ESI = 3, but safety rule mandates ESI <= 2)
        override_triggered = False
        final_safe_esi = proposed_esi
        if proposed_esi > mandatory_max_esi:
            override_triggered = True
            final_safe_esi = mandatory_max_esi
            triggered_rules.append({
                "rule_id": "SF-06",
                "rule_name": "Safety Gate Override — Under-triage Mitigation",
                "severity": "CRITICAL",
                "reason": f"Proposed ESI level {proposed_esi} downgraded by safety rule to Level {mandatory_max_esi} to prevent under-triage error.",
                "action": f"Override ESI from {proposed_esi} to {mandatory_max_esi}"
            })

        output_payload = {
            "safety_gate_passed": not override_triggered,
            "requires_escalation": requires_escalation,
            "proposed_esi": proposed_esi,
            "final_safe_esi": final_safe_esi,
            "override_applied": override_triggered,
            "triggered_rules": triggered_rules,
            "escalation_reason": triggered_rules[0]["reason"] if triggered_rules else "No high-risk safety rules triggered."
        }

        return self._finalize_execution_record(exec_record, output_payload, confidence_score=1.0)
