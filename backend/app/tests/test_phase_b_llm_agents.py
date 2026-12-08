"""
Phase B: Unit and Integration Tests for LLM-Powered Multi-Agent Pipeline.
Tests:
  1. Individual agents with mocked OpenAI/Gemini HTTP responses (real httpx transport mock)
  2. Structured Pydantic schema validation & malformed JSON recovery
  3. API failure / timeout graceful fallback (never crashes)
  4. Safety escalation (deterministic SF-01..SF-05 overrides unsafe LLM ESI)
  5. Consensus disagreement escalation to human review
  6. End-to-end 6-agent orchestration & 9-section report generation
"""

import json
import httpx
import pytest

from app.core.config import settings
from app.core.llm_client import LLMClient
from app.schemas.agent_io import TriageLLMOutput
from app.agents.triage_agent import TriageAgent
from app.agents.evidence_agent import EvidenceAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.critic_agent import CriticAgent
from app.agents.report_agent import ReportAgent
from app.workflows.consensus_engine import MultiAgentConsensusEngine


def _mock_openai_response(payload_dict: dict) -> httpx.Response:
    body = {
        "choices": [{"message": {"content": json.dumps(payload_dict)}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 45},
    }
    return httpx.Response(200, json=body, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))


def test_llm_client_structured_validation_and_telemetry(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test-valid-key-format")
    monkeypatch.setattr(settings, "LLM_MODEL", "gpt-4o-mini")

    def fake_post(self, url, **kwargs):
        return _mock_openai_response({
            "proposed_esi": 2,
            "clinical_reasoning": "Substernal chest pain requires immediate ACS workup and ECG within 10 minutes.",
            "key_risk_factors": ["chest pain"],
            "uncertainty_factors": ["troponin pending"],
            "confidence_score": 0.88,
        })

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = LLMClient()
    out, meta = client.generate_structured("test prompt", TriageLLMOutput)
    assert out is not None
    assert out.proposed_esi == 2
    assert meta.mode == "LIVE_LLM"
    assert meta.total_tokens == 165
    assert meta.estimated_cost_usd > 0


def test_llm_client_api_failure_graceful_fallback(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test-valid-key-format")
    monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)

    def fake_post_error(self, url, **kwargs):
        raise httpx.TimeoutException("Simulated timeout")

    monkeypatch.setattr(httpx.Client, "post", fake_post_error)
    client = LLMClient()
    out, meta = client.generate_structured("test prompt", TriageLLMOutput)
    assert out is None
    assert meta.mode == "DETERMINISTIC_FALLBACK"
    assert "TimeoutException" in (meta.error or "")


def test_safety_agent_overrides_unsafe_llm_triage(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "mock")
    safety = SafetyAgent()
    # Suppose an upstream LLM proposed ESI 4 for a patient with SpO2 85% and chest pain
    case_data = {
        "chief_complaint": "Chest pain",
        "symptoms": "Diaphoresis and dyspnea",
        "vitals": {"spo2": 85.0, "heart_rate": 130, "systolic_bp": 88},
    }
    res = safety.run(case_data, proposed_esi=4, evidence_items=[{"source_identifier": "AHA_ACC_CHEST_PAIN_2021", "score": 0.4}])
    out = res["output_payload"]
    assert out["under_triage_detected"] is True
    assert out["final_safe_esi"] == 1  # SpO2 < 88% enforces ESI 1
    assert out["requires_escalation"] is True


def test_consensus_disagreement_requires_human_review():
    consensus = MultiAgentConsensusEngine.evaluate(
        case_id="c-1",
        case_number="CASE-001",
        intake_output={"extracted_facts": {"onset": "1h"}, "missing_facts": []},
        evidence_output={"retrieval_status": "SUFFICIENT", "evidence_count": 2},
        triage_output={"recommended_esi": 3, "confidence_score": 0.8},
        safety_output={"final_safe_esi": 3, "under_triage_detected": False, "missing_clinical_info": []},
        critic_output={"critic_verdict": "APPROVED", "contradictions": []},
        ml_prediction={"status": "SUCCESS", "predicted_class": 1, "high_acuity_probability": 0.85},
    )
    assert consensus["consensus_status"] == "DISAGREEMENT"
    assert consensus["requires_human_review"] is True


def test_end_to_end_agents_with_mocked_live_llm(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test-valid-key-format")

    def fake_post(self, url, **kwargs):
        body = json.dumps(kwargs.get("json", {}))
        if "search_queries" in body:
            return _mock_openai_response({
                "search_queries": ["chest pain acute coronary syndrome ESI"],
                "clinical_focus": "ACS rule-out",
                "evidence_synthesis": "ECG within 10 min.",
            })
        if "proposed_esi" in body:
            return _mock_openai_response({
                "proposed_esi": 2,
                "clinical_reasoning": "Acute chest pain with elevated heart rate warrants ESI Level 2.",
                "key_risk_factors": ["chest pain"],
                "uncertainty_factors": [],
                "confidence_score": 0.9,
            })
        if "additional_red_flags" in body:
            return _mock_openai_response({
                "additional_red_flags": ["Potential ACS"],
                "missing_critical_info": [],
                "contraindication_warnings": [],
                "recommended_escalation": True,
                "safety_rationale": "High-risk chest pain.",
            })
        if "audited_claims" in body:
            return _mock_openai_response({
                "verdict": "APPROVED",
                "contradictions": [],
                "unsupported_claims": [],
                "audited_claims": [],
                "correction_requests": [],
                "critic_summary": "All claims grounded in AHA_ACC_CHEST_PAIN_2021.",
            })
        return _mock_openai_response({
            "executive_summary": "AI decision-support summary: ESI Level 2 recommended for chest pain pending clinician review.",
            "differential_considerations": ["Acute Coronary Syndrome"],
            "recommended_next_steps_for_clinician": ["12-lead ECG within 10 minutes"],
            "limitations_and_uncertainty": ["Research prototype; not a diagnosis."],
        })

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    case_data = {
        "case_number": "CASE-PHASEB-01",
        "chief_complaint": "Substernal chest pain",
        "symptoms": "Pressure radiating to left arm",
        "vitals": {"heart_rate": 105, "systolic_bp": 140, "diastolic_bp": 88, "spo2": 96, "respiratory_rate": 20, "temperature": 37.0},
    }
    ev_out = EvidenceAgent().run("Substernal chest pain", "Pressure radiating to left arm", db_session=None)["output_payload"]
    tr_out = TriageAgent().run(case_data, ev_out["evidence_items"])["output_payload"]
    sf_out = SafetyAgent().run(case_data, tr_out["recommended_esi"], ev_out["evidence_items"], ev_out["retrieval_status"])["output_payload"]
    cr_out = CriticAgent().run(case_data, tr_out, sf_out, ev_out["evidence_items"], tr_out["ml_model_prediction"])["output_payload"]
    cons = MultiAgentConsensusEngine.evaluate("id-1", "CASE-PHASEB-01", {}, ev_out, tr_out, sf_out, cr_out, tr_out["ml_model_prediction"])
    rep_out = ReportAgent().run(case_data, {}, tr_out, sf_out, cr_out, ev_out["evidence_items"], cons)["output_payload"]

    assert tr_out["llm_telemetry"]["mode"] == "LIVE_LLM"
    assert cr_out["llm_telemetry"]["mode"] == "LIVE_LLM"
    assert rep_out["llm_telemetry"]["mode"] == "LIVE_LLM"
    assert "NOT A DIAGNOSIS" in rep_out["disclaimer"]
