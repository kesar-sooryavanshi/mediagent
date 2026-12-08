"""
Versioned Prompt Templates for MediAgent Phase B Multi-Agent Pipeline.
All prompts enforce non-diagnostic, non-prescriptive decision-support boundaries.
"""

PROMPT_VERSION = "v2.0-phase-b"

SAFETY_SYSTEM_PREAMBLE = (
    "You are a clinical decision-support research assistant in an Emergency Department triage pipeline. "
    "STRICT SAFETY RULES: "
    "(1) Never provide an autonomous medical diagnosis or prescribe medications/treatments. "
    "(2) Never invent vital signs, patient facts, or medical citations. "
    "(3) Explicitly preserve uncertainty when clinical data is missing. "
    "(4) Return ONLY valid JSON matching the requested schema."
)

TRIAGE_PROMPT_TEMPLATE = """Analyze the following Emergency Department intake presentation and assign a provisional ESI level (1=Resuscitation, 2=Emergent, 3=Urgent, 4=Less Urgent, 5=Non-Urgent).
Clearly distinguish the statistical ML model prior from your clinical guideline reasoning.

Patient Intake:
- Chief Complaint: {chief_complaint}
- Symptoms: {symptoms}
- Onset/Duration: {onset_duration}
- Medical History: {medical_history}
- Vitals: {vitals}
- Statistical ML Model Prior (XGBoost): {ml_summary}
- Retrieved Guideline Snippets: {evidence_summary}

Return JSON with exact keys:
{{"proposed_esi": int (1-5), "clinical_reasoning": str, "key_risk_factors": [str], "uncertainty_factors": [str], "confidence_score": float (0.0-1.0)}}"""

EVIDENCE_QUERY_PROMPT_TEMPLATE = """Given the patient presentation below, generate 1 to 3 concise clinical guideline search queries to retrieve relevant Emergency Severity Index (ESI) or acute care protocols.

Chief Complaint: {chief_complaint}
Symptoms: {symptoms}

Return JSON with exact keys:
{{"search_queries": [str], "clinical_focus": str, "evidence_synthesis": str}}"""

SAFETY_PROMPT_TEMPLATE = """Audit the proposed triage decision for missed red flags, missing critical information, contraindications, or unsafe under-triage.

Patient Intake: {case_summary}
Proposed ESI: {proposed_esi}
Deterministic Rules Already Triggered: {triggered_rules}
Retrieved Evidence Status: {evidence_status}

Return JSON with exact keys:
{{"additional_red_flags": [str], "missing_critical_info": [str], "contraindication_warnings": [str], "recommended_escalation": bool, "safety_rationale": str}}"""

CRITIC_PROMPT_TEMPLATE = """Perform an adversarial verification audit across all upstream agent outputs.
Verify that claims are grounded ONLY in the provided retrieved source IDs. Flag any contradiction between Triage, ML, and Safety.

Patient Intake: {case_summary}
Triage Output: {triage_summary}
ML Prediction: {ml_summary}
Safety Output: {safety_summary}
Available Retrieved Sources (ONLY cite these IDs): {evidence_sources}

Return JSON with exact keys:
{{"verdict": "APPROVED"|"APPROVED_WITH_WARNINGS"|"REJECTED_NEEDS_REVIEW", "contradictions": [str], "unsupported_claims": [str], "audited_claims": [{{"claim": str, "cited_source_id": str|null, "status": "SUPPORTED"|"PARTIALLY_SUPPORTED"|"UNSUPPORTED", "reason": str}}], "correction_requests": [str], "critic_summary": str}}"""

REPORT_PROMPT_TEMPLATE = """Synthesize a concise, clinician-facing AI decision-support summary (NOT a diagnosis or prescription).
Reference only verified facts, retrieved citations, and explicit uncertainties.

Case Summary: {case_summary}
Final Recommended ESI: {final_esi}
ML Prediction: {ml_summary}
Safety Findings: {safety_summary}
Critic Verdict: {critic_summary}
Evidence Citations: {evidence_sources}

Return JSON with exact keys:
{{"executive_summary": str, "differential_considerations": [str], "recommended_next_steps_for_clinician": [str], "limitations_and_uncertainty": [str]}}"""
