from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any
from datetime import datetime

# Vitals Schema
class VitalsInput(BaseModel):
    temperature: Optional[float] = Field(None, description="Body temperature in °C or °F")
    temp_unit: Optional[str] = Field("°F", description="Unit °F or °C")
    heart_rate: Optional[int] = Field(None, description="Heart rate in bpm")
    systolic_bp: Optional[int] = Field(None, description="Systolic blood pressure in mmHg")
    diastolic_bp: Optional[int] = Field(None, description="Diastolic blood pressure in mmHg")
    respiratory_rate: Optional[int] = Field(None, description="Respiratory rate in breaths/min")
    spo2: Optional[float] = Field(None, description="Oxygen saturation in %")
    measurement_time: Optional[str] = None
    measurement_source: Optional[str] = Field("Triage Desk", description="Source of vitals")

# Patient Intake Schema
class IntakeCreate(BaseModel):
    # Demographics
    patient_age: Optional[str] = "45"
    patient_gender: Optional[str] = "Female"
    language: Optional[str] = "English"
    encounter_type: Optional[str] = "Emergency Department"
    consent_given: bool = True
    
    # Presenting concern
    chief_complaint: str = Field(..., json_schema_extra={"example": "Acute onset chest pressure and shortness of breath"})
    symptoms: str = Field(..., json_schema_extra={"example": "Substernal chest tightness radiating to left jaw, started 30 mins ago during light exertion"})
    onset_duration: Optional[str] = "30 minutes ago"
    severity: Optional[str] = "8/10"
    symptom_progression: Optional[str] = "Worsening over last 15 minutes"
    
    # History
    medical_history: Optional[str] = "Hypertension, Type 2 Diabetes"
    medications: Optional[str] = "Lisinopril 10mg daily, Metformin 500mg BD"
    allergies: Optional[str] = "Penicillin"
    
    # Vitals
    vitals: Optional[VitalsInput] = None

# Case Schemas
class CaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_number: str
    status: str
    priority: str
    esi_level: Optional[int] = None
    patient_age: Optional[str] = None
    patient_gender: Optional[str] = None
    language: Optional[str] = None
    encounter_type: Optional[str] = None
    consent_given: bool = True
    chief_complaint: str
    symptoms: str
    onset_duration: Optional[str] = None
    severity: Optional[str] = None
    symptom_progression: Optional[str] = None
    medical_history: Optional[str] = None
    medications: Optional[str] = None
    allergies: Optional[str] = None
    vitals: Optional[Dict[str, Any]] = None
    extracted_facts: Optional[Dict[str, Any]] = None
    missing_facts: Optional[List[str]] = None
    safety_flags: Optional[List[Dict[str, Any]]] = None
    is_demo: bool = False
    created_at: datetime
    updated_at: datetime

# Evidence Chunk & RAG Search
class EvidenceChunkResponse(BaseModel):
    id: str
    document_title: str
    source_identifier: str
    section: Optional[str] = None
    content: str
    publication_date: Optional[str] = None
    score: Optional[float] = 0.0

# Citation Schema
class Citation(BaseModel):
    chunk_id: str
    source_title: str
    source_identifier: str
    claim: str
    passage_snippet: str
    support_status: str # SUPPORTED, PARTIALLY_SUPPORTED, UNVERIFIED, CONTRADICTED

# Agent Execution Schema
class AgentExecutionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: str
    agent_name: str
    step_name: str
    status: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: float
    input_payload: Optional[Dict[str, Any]] = None
    output_payload: Optional[Dict[str, Any]] = None
    evidence_used: Optional[List[Dict[str, Any]]] = None
    confidence_score: Optional[float] = None
    error_message: Optional[str] = None
    created_at: datetime

# Clinical Report Schemas
class ReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: str
    version: int
    title: str
    summary: str
    patient_reported_symptoms: Optional[str] = None
    vitals_summary: Optional[str] = None
    missing_information: Optional[List[str]] = None
    triage_recommendation: str
    esi_level: Optional[int] = None
    rationale: str
    evidence_citations: Optional[List[Dict[str, Any]]] = None
    safety_findings: Optional[List[Dict[str, Any]]] = None
    verification_status: str
    review_status: str
    disclaimer: str
    created_at: datetime
    updated_at: datetime

# Clinician Review Request & Response
class ClinicianReviewCreate(BaseModel):
    decision: str = Field(..., json_schema_extra={"example": "APPROVE"}) # APPROVE, MODIFY, REJECT, OVERRIDE
    override_esi_level: Optional[int] = Field(None, description="Required if decision is OVERRIDE (1-5)")
    override_reason: Optional[str] = Field(None, description="Required if decision is OVERRIDE")
    review_notes: Optional[str] = None

class ClinicianReviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    report_id: str
    case_id: str
    reviewer_id: str
    reviewer_name: str
    decision: str
    override_esi_level: Optional[int] = None
    override_reason: Optional[str] = None
    review_notes: Optional[str] = None
    reviewed_at: datetime

# Audit Event Schema
class AuditEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: Optional[str] = None
    event_type: str
    actor: str
    description: str
    event_data: Optional[Dict[str, Any]] = None
    timestamp: datetime

# Research Evaluation Schemas
class EvaluationRunCreate(BaseModel):
    baseline_type: str = Field("F", description="A: Rules, B: Single-LLM, C: RAG, D: Multi-Agent, E: Multi-Agent + Critic, F: Full Pipeline")
    dataset_name: Optional[str] = "ESI Handbook 60-Vignette Benchmark"

class EvaluationSummaryResponse(BaseModel):
    experiment_id: str
    name: str
    baseline_type: str
    total_cases: int
    exact_match_accuracy: float
    within_one_accuracy: float
    under_triage_rate: float
    over_triage_rate: float
    high_risk_sensitivity: float
    supported_claims_ratio: float
    mean_latency_ms: float
    estimated_cost_usd: float
    confusion_matrix: Dict[str, Dict[str, int]]

# Auth Schemas
class UserLogin(BaseModel):
    email: str
    password: str

class UserCreate(BaseModel):
    email: str
    password: str
    full_name: str
    role: Optional[str] = "CLINICIAN"

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse

# Research Scanner & Analysis Schemas
class ResearchDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    filename: str
    title: str
    file_type: str
    file_path: str
    file_size: int
    page_count: int
    ocr_applied: bool
    status: str
    extracted_text: Optional[str] = None
    page_data: Optional[List[Dict[str, Any]]] = None
    created_at: datetime

class ResearchAnalysisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    document_id: str
    objectives: Optional[str] = None
    methodology: Optional[str] = None
    gbm_models: Optional[List[Dict[str, Any]]] = None
    xai_techniques: Optional[List[Dict[str, Any]]] = None
    equations: Optional[List[Dict[str, Any]]] = None
    datasets: Optional[List[Dict[str, Any]]] = None
    evaluation_metrics: Optional[List[Dict[str, Any]]] = None
    results: Optional[str] = None
    limitations: Optional[str] = None
    verified_findings: Optional[List[Dict[str, Any]]] = None
    research_gaps: Optional[List[Dict[str, Any]]] = None
    tables: Optional[List[Dict[str, Any]]] = None
    charts: Optional[List[Dict[str, Any]]] = None
    references: Optional[List[Dict[str, Any]]] = None
    created_at: datetime

# GBM + XAI Lab Schemas
class GBMTrainRequest(BaseModel):
    name: Optional[str] = "GBM Triage Acuity Predictor"
    dataset_name: Optional[str] = "clinical_triage" # clinical_triage, heart_disease, custom
    n_estimators: Optional[int] = 100
    learning_rate: Optional[float] = 0.1
    max_depth: Optional[int] = 3
    subsample: Optional[float] = 1.0
    optimize_hyperparams: Optional[bool] = True

class GBMExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    dataset_name: str
    sample_count: int
    feature_count: int
    feature_names: Optional[List[str]] = None
    target_name: str
    baseline_hyperparameters: Optional[Dict[str, Any]] = None
    tuned_hyperparameters: Optional[Dict[str, Any]] = None
    baseline_metrics: Optional[Dict[str, Any]] = None
    tuned_metrics: Optional[Dict[str, Any]] = None
    metrics_delta: Optional[Dict[str, Any]] = None
    confusion_matrix_baseline: Optional[Dict[str, Any]] = None
    confusion_matrix_tuned: Optional[Dict[str, Any]] = None
    shap_feature_importance: Optional[List[Dict[str, Any]]] = None
    shap_beeswarm_data: Optional[List[Dict[str, Any]]] = None
    sample_explanations: Optional[List[Dict[str, Any]]] = None
    status: str
    created_at: datetime

# Exported Report Schema
class ExportedReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    title: str
    report_type: str
    format: str
    file_path: str
    file_size: int
    filename: str
    created_at: datetime

