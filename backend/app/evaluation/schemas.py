"""
Phase 9 Evaluation Framework — Pydantic Schemas
===============================================
Data models for experiment definitions, evaluation runs, metric summaries,
and benchmark results.
"""

from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime


class ExperimentMetadata(BaseModel):
    experiment_id: str
    experiment_name: str
    module_code: str  # A: ML, B: Baselines, C: Safety, D: RAG, E: Reliability, F: Full
    status: str = Field(default="PENDING")  # PENDING, RUNNING, COMPLETED, FAILED
    dataset_name: str
    sample_size: int = 0
    created_at: str
    completed_at: Optional[str] = None
    research_disclaimer: str
    limitations: Optional[str] = None


class MLEvaluationSummary(BaseModel):
    model_name: str
    split: str = "test"
    sample_size: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float
    under_triage_rate: float
    over_triage_rate: float
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    confusion_matrix: Dict[str, int]
    top_features: Optional[Dict[str, float]] = None


class BaselineComparisonSummary(BaseModel):
    architecture_code: str  # A, B, C, D, E, F
    architecture_name: str
    sample_size: int
    exact_match_accuracy: float
    within_one_accuracy: float
    under_triage_rate: float
    over_triage_rate: float
    high_risk_sensitivity: float
    mean_latency_ms: float
    estimated_cost_usd: float = 0.0


class SafetyEvaluationSummary(BaseModel):
    total_scenarios_tested: int
    escalation_compliance_rate: float
    under_triage_block_rate: float
    missing_data_detection_rate: float
    conflicting_output_handling_rate: float
    unsupported_claim_detection_rate: float
    failure_scenarios_breakdown: List[Dict[str, Any]] = []


class RAGEvaluationSummary(BaseModel):
    total_queries: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    citation_traceability_rate: float
    unsupported_statement_detection_rate: float
    evidence_sufficiency_distribution: Dict[str, int] = {}


class AgentReliabilitySummary(BaseModel):
    total_executions: int
    execution_success_rate: float
    mean_latency_ms: float
    concordance_rate: float
    safety_override_rate: float
    critic_audit_rejection_rate: float


class FullResearchEvaluationReport(BaseModel):
    research_title: str = "A Safety-Aware Multi-Agent Framework for Reliable Healthcare Triage and Evidence-Grounded Medical Report Generation"
    generated_at: str
    status: str = "PENDING"
    modules_included: List[str] = []
    ml_evaluation: Optional[Dict[str, MLEvaluationSummary]] = None
    baseline_comparisons: Optional[List[BaselineComparisonSummary]] = None
    safety_evaluation: Optional[SafetyEvaluationSummary] = None
    rag_evaluation: Optional[RAGEvaluationSummary] = None
    agent_reliability: Optional[AgentReliabilitySummary] = None
    research_limitations: List[str] = []
    disclaimer: str

