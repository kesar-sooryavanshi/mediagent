"""
Validated Pydantic v2 schemas for Phase B LLM-powered inter-agent communication.
All LLM responses must validate against these schemas before downstream consumption.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class LLMCallMetadata(BaseModel):
    provider: str
    model: str
    prompt_version: str
    mode: Literal["LIVE_LLM", "DETERMINISTIC_FALLBACK"]
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: Optional[str] = None


class TriageLLMOutput(BaseModel):
    proposed_esi: int = Field(..., ge=1, le=5)
    clinical_reasoning: str = Field(..., min_length=10)
    key_risk_factors: List[str] = Field(default_factory=list)
    uncertainty_factors: List[str] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class EvidenceQueryLLMOutput(BaseModel):
    search_queries: List[str] = Field(..., min_length=1, max_length=4)
    clinical_focus: str = Field(..., min_length=3)
    evidence_synthesis: str = Field(default="")


class SafetyLLMOutput(BaseModel):
    additional_red_flags: List[str] = Field(default_factory=list)
    missing_critical_info: List[str] = Field(default_factory=list)
    contraindication_warnings: List[str] = Field(default_factory=list)
    recommended_escalation: bool = False
    safety_rationale: str = Field(default="")


class CriticClaimAudit(BaseModel):
    claim: str
    cited_source_id: Optional[str] = None
    status: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    reason: str = ""


class CriticLLMOutput(BaseModel):
    verdict: Literal["APPROVED", "APPROVED_WITH_WARNINGS", "REJECTED_NEEDS_REVIEW"]
    contradictions: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    audited_claims: List[CriticClaimAudit] = Field(default_factory=list)
    correction_requests: List[str] = Field(default_factory=list)
    critic_summary: str = Field(..., min_length=5)


class ReportLLMOutput(BaseModel):
    executive_summary: str = Field(..., min_length=10)
    differential_considerations: List[str] = Field(default_factory=list)
    recommended_next_steps_for_clinician: List[str] = Field(default_factory=list)
    limitations_and_uncertainty: List[str] = Field(default_factory=list)
