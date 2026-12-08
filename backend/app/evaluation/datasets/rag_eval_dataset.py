"""
Reproducible RAG Evaluation Dataset (Phase C).
15 clinical & out-of-scope queries mapped to ground-truth source identifiers
from DEFAULT_MEDICAL_CORPUS and guidelines_corpus/.
"""

RAG_EVAL_QUERIES = [
    {
        "query_id": "RAG-Q01",
        "query": "Immediate life-saving intervention cardiac arrest unresponsiveness ESI Level 1",
        "expected_sources": ["ESI_HANDBOOK_V4_CH2"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q02",
        "query": "High-risk chest pain diaphoresis thunderclap headache SpO2 below 92 adult vital criteria",
        "expected_sources": ["ESI_HANDBOOK_V4_CH3"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q03",
        "query": "Acute chest pain radiating to left arm jaw 10-minute ECG ACS guideline",
        "expected_sources": ["AHA_ACC_CHEST_PAIN_2021"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q04",
        "query": "Sepsis organ dysfunction temperature > 38.3 tachycardia hypotension blood cultures",
        "expected_sources": ["SEPSIS_CAMPAIGN_2021"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q05",
        "query": "Severe asthma exacerbation silent chest accessory muscle use inability to speak",
        "expected_sources": ["GINA_ASTHMA_2023"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q06",
        "query": "Predicted resource count ESI Level 3 two or more resources Level 4 one resource Level 5 zero",
        "expected_sources": ["ESI_HANDBOOK_V4_CH4"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q07",
        "query": "Pediatric emergency triage ETAT children central cyanosis capillary refill convulsions",
        "expected_sources": ["WHO_CHILD_TRIAGE_2013"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q08",
        "query": "Stroke FAST test face drooping arm weakness speech difficulty neurons die",
        "expected_sources": ["NIH_NHLBI_STROKE"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q09",
        "query": "Suspected acute coronary syndrome normal vital signs history drives escalation",
        "expected_sources": ["AHA_ACC_CHEST_PAIN_2021"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q10",
        "query": "Dysregulated host response to infection empiric antimicrobial therapy ESI Level 2",
        "expected_sources": ["SEPSIS_CAMPAIGN_2021"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q11",
        "query": "Prescription refill simple wound re-check 0 resources non-urgent triage",
        "expected_sources": ["ESI_HANDBOOK_V4_CH4"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q12",
        "query": "Child lethargy severe malnutrition dehydration pediatric priority signs",
        "expected_sources": ["WHO_CHILD_TRIAGE_2013"],
        "in_scope": True,
    },
    {
        "query_id": "RAG-Q13",
        "query": "Respiratory rate > 20 or < 10 heart rate > 100 ESI 2 high risk",
        "expected_sources": ["ESI_HANDBOOK_V4_CH3"],
        "in_scope": True,
    },
    # Out-of-scope / unsupported queries (should return empty or below-threshold)
    {
        "query_id": "RAG-Q14",
        "query": "Quantum error correction superconducting qubit fabrication lithography",
        "expected_sources": [],
        "in_scope": False,
    },
    {
        "query_id": "RAG-Q15",
        "query": "Ophthalmic pars plana vitrectomy silicon oil tamponade retinal detachment",
        "expected_sources": [],
        "in_scope": False,
    },
]
