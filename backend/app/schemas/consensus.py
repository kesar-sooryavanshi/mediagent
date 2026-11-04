from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any
from datetime import datetime

class AgentResponse(BaseModel):
    """Normalized response schema for any participating agent in MediAgent."""
    agent_name: str
    step_name: str
    status: str = "COMPLETED"  # COMPLETED, FAILED, ESCALATED, WARNING
    recommended_esi: Optional[int] = None
    confidence_score: float = Field(ge=0.0, le=1.0, default=0.85)
    evidence_used: List[Dict[str, Any]] = []
    identified_risks: List[str] = []
    missing_information: List[str] = []
    output_summary: str = ""
    details: Dict[str, Any] = {}
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

class SafetyAssessment(BaseModel):
    """Structured assessment produced by the Safety Agent."""
    triggered_rules: List[Dict[str, Any]] = []
    requires_escalation: bool = False
    under_triage_detected: bool = False
    proposed_esi: Optional[int] = None
    final_safe_esi: int = 3
    evidence_sufficiency: str = "SUFFICIENT"  # SUFFICIENT, LIMITED, INSUFFICIENT, NOT_FOUND
    contradictions_found: List[str] = []
    missing_clinical_info: List[str] = []
    safety_notes: List[str] = []
    escalation_reason: Optional[str] = None
    safety_gate_passed: bool = True

class CriticFeedback(BaseModel):
    """Structured feedback and audit critique from the Critic Agent."""
    critic_verdict: str = "APPROVED"  # APPROVED, APPROVED_WITH_WARNINGS, REJECTED_NEEDS_REVIEW
    contradictions: List[str] = []
    unsupported_claims: List[str] = []
    missing_information: List[str] = []
    unsupported_assumptions: List[str] = []
    confidence_calibration_notes: str = ""
    critic_explanation: str = ""
    supported_claims_ratio: float = 1.0
    audited_claims: List[Dict[str, Any]] = []

class ConsensusResult(BaseModel):
    """Multi-Agent Consensus outcome for clinical risk stratification."""
    case_id: str
    case_number: str
    consensus_status: str  # UNANIMOUS, MAJORITY, SAFETY_OVERRIDE, CRITIC_OVERRIDE, DISAGREEMENT, INSUFFICIENT_DATA
    final_recommended_esi: int
    requires_human_review: bool
    escalation_reasons: List[str] = []
    agent_outputs: Dict[str, Any] = {}
    critic_feedback: Optional[CriticFeedback] = None
    safety_assessment: Optional[SafetyAssessment] = None
    ml_prediction_summary: Optional[Dict[str, Any]] = None
    explanation: str
    evaluated_at: str

class HumanReviewRecord(BaseModel):
    """Clinician-in-the-loop review record and sign-off."""
    case_id: str
    reviewer_id: str
    reviewer_name: str
    status: str  # PENDING_REVIEW, REQUIRES_HUMAN_REVIEW, REVIEWED, REJECTED, INSUFFICIENT_INFORMATION
    clinician_esi: Optional[int] = None
    override_reason: Optional[str] = None
    clinical_notes: str = ""
    reviewed_at: Optional[str] = None

