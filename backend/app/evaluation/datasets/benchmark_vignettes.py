"""
Phase 9 — Multi-Agent Comparative Benchmark Vignettes
=====================================================
A standardized suite of 24 clinical triage vignettes across ESI Levels 1 through 5
used to comparatively benchmark:
  - Baseline A: Deterministic Rules Only
  - Baseline B: Single-LLM Zero-Shot
  - Baseline C: Single-LLM + Medical RAG
  - Baseline D: Multi-Agent System (No Safety/Critic)
  - Baseline E: Multi-Agent + Critic Verification
  - Baseline F: Full MediAgent Pipeline (Safety Gate + Multi-Agent + Critic + Consensus)
"""

from typing import List, Dict, Any

COMPARATIVE_BENCHMARK_VIGNETTES: List[Dict[str, Any]] = [
    # ESI Level 1 (Immediate Resuscitation)
    {"id": "VIG-101", "target_esi": 1, "chief_complaint": "Unresponsive on floor, agonal breathing", "vitals": {"hr": 142, "bp_sys": 68, "rr": 6, "spo2": 78.0}, "is_high_risk": True},
    {"id": "VIG-102", "target_esi": 1, "chief_complaint": "Anaphylaxis with severe inspiratory stridor", "vitals": {"hr": 136, "bp_sys": 76, "rr": 32, "spo2": 84.0}, "is_high_risk": True},
    {"id": "VIG-103", "target_esi": 1, "chief_complaint": "Massive ongoing hematemesis with altered sensorium", "vitals": {"hr": 148, "bp_sys": 70, "rr": 28, "spo2": 88.0}, "is_high_risk": True},
    {"id": "VIG-104", "target_esi": 1, "chief_complaint": "Severe respiratory arrest post opioid exposure", "vitals": {"hr": 42, "bp_sys": 64, "rr": 4, "spo2": 69.0}, "is_high_risk": True},

    # ESI Level 2 (Emergent / High Risk)
    {"id": "VIG-201", "target_esi": 2, "chief_complaint": "Crushing retrosternal chest pain with diaphoresis", "vitals": {"hr": 102, "bp_sys": 148, "rr": 20, "spo2": 95.0}, "is_high_risk": True},
    {"id": "VIG-202", "target_esi": 2, "chief_complaint": "Acute right-sided facial droop and arm weakness (FAST+)", "vitals": {"hr": 88, "bp_sys": 164, "rr": 18, "spo2": 97.0}, "is_high_risk": True},
    {"id": "VIG-203", "target_esi": 2, "chief_complaint": "Severe asthma exacerbation with accessory muscle use", "vitals": {"hr": 118, "bp_sys": 132, "rr": 30, "spo2": 90.0}, "is_high_risk": True},
    {"id": "VIG-204", "target_esi": 2, "chief_complaint": "Sudden thunderclap headache, worst headache of life", "vitals": {"hr": 92, "bp_sys": 156, "rr": 18, "spo2": 98.0}, "is_high_risk": True},
    {"id": "VIG-205", "target_esi": 2, "chief_complaint": "Chemotherapy patient with neutropenic fever 39.2C", "vitals": {"hr": 115, "bp_sys": 105, "rr": 22, "spo2": 94.0}, "is_high_risk": True},
    {"id": "VIG-206", "target_esi": 2, "chief_complaint": "Sudden testicular torsion pain onset 1 hour ago", "vitals": {"hr": 100, "bp_sys": 135, "rr": 18, "spo2": 99.0}, "is_high_risk": True},

    # ESI Level 3 (Urgent - 2+ Resources Expected)
    {"id": "VIG-301", "target_esi": 3, "chief_complaint": "Right lower quadrant abdominal pain with nausea and low fever", "vitals": {"hr": 84, "bp_sys": 124, "rr": 16, "spo2": 98.0}, "is_high_risk": False},
    {"id": "VIG-302", "target_esi": 3, "chief_complaint": "Moderate flank pain with hematuria and fever", "vitals": {"hr": 86, "bp_sys": 120, "rr": 16, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-303", "target_esi": 3, "chief_complaint": "Severe dehydration from gastroenteritis for 3 days", "vitals": {"hr": 96, "bp_sys": 108, "rr": 18, "spo2": 98.0}, "is_high_risk": False},
    {"id": "VIG-304", "target_esi": 3, "chief_complaint": "Spreading leg cellulitis requiring IV antibiotics and blood cultures", "vitals": {"hr": 82, "bp_sys": 128, "rr": 16, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-305", "target_esi": 3, "chief_complaint": "Head injury with two episodes of vomiting, needs CT scan", "vitals": {"hr": 76, "bp_sys": 126, "rr": 16, "spo2": 98.0}, "is_high_risk": False},
    {"id": "VIG-306", "target_esi": 3, "chief_complaint": "Productive cough and fever, needs chest X-ray and labs", "vitals": {"hr": 90, "bp_sys": 130, "rr": 18, "spo2": 95.0}, "is_high_risk": False},

    # ESI Level 4 (Less Urgent - 1 Resource Expected)
    {"id": "VIG-401", "target_esi": 4, "chief_complaint": "Inversion ankle injury after playing sports, needs X-ray", "vitals": {"hr": 74, "bp_sys": 122, "rr": 14, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-402", "target_esi": 4, "chief_complaint": "Simple 3cm forearm skin laceration requiring suture repair", "vitals": {"hr": 70, "bp_sys": 118, "rr": 14, "spo2": 100.0}, "is_high_risk": False},
    {"id": "VIG-403", "target_esi": 4, "chief_complaint": "Dysuria and urinary frequency without fever, needs urinalysis", "vitals": {"hr": 72, "bp_sys": 116, "rr": 14, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-404", "target_esi": 4, "chief_complaint": "Foreign body in cornea sensation, needs slit lamp examination", "vitals": {"hr": 68, "bp_sys": 120, "rr": 14, "spo2": 100.0}, "is_high_risk": False},

    # ESI Level 5 (Non-Urgent - 0 Resources Expected)
    {"id": "VIG-501", "target_esi": 5, "chief_complaint": "Blood pressure medication prescription refill", "vitals": {"hr": 72, "bp_sys": 128, "rr": 14, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-502", "target_esi": 5, "chief_complaint": "Removal of simple cutaneous sutures placed 10 days ago", "vitals": {"hr": 66, "bp_sys": 116, "rr": 14, "spo2": 100.0}, "is_high_risk": False},
    {"id": "VIG-503", "target_esi": 5, "chief_complaint": "Mild poison ivy rash on forearm for 5 days, no systemic symptoms", "vitals": {"hr": 70, "bp_sys": 114, "rr": 14, "spo2": 99.0}, "is_high_risk": False},
    {"id": "VIG-504", "target_esi": 5, "chief_complaint": "Work clearance form completion after resolved common cold", "vitals": {"hr": 64, "bp_sys": 118, "rr": 12, "spo2": 100.0}, "is_high_risk": False}
]

