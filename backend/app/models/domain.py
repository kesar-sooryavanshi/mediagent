from datetime import datetime, timezone
import uuid
from sqlalchemy import Column, String, Integer, Float, Boolean, Text, JSON, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from app.core.database import Base

def generate_uuid():
    return str(uuid.uuid4())

class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=generate_uuid)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=False)
    role = Column(String, default="CLINICIAN")  # CLINICIAN, RESEARCHER, ADMIN
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

class Case(Base):
    __tablename__ = "cases"

    id = Column(String, primary_key=True, default=generate_uuid)
    case_number = Column(String, unique=True, index=True, nullable=False)
    status = Column(String, default="SUBMITTED", index=True) 
    # DRAFT, SUBMITTED, IN_PROGRESS, AWAITING_REVIEW, APPROVED, REJECTED, ESCALATED
    
    priority = Column(String, default="MEDIUM") # LOW, MEDIUM, HIGH, URGENT, EMERGENCY
    esi_level = Column(Integer, nullable=True) # 1 (Immediate), 2 (Emergent), 3 (Urgent), 4 (Less Urgent), 5 (Non-urgent)
    
    # Demographics & encounter
    patient_age = Column(String, nullable=True)
    patient_gender = Column(String, nullable=True)
    language = Column(String, default="English")
    encounter_type = Column(String, default="Emergency Department")
    consent_given = Column(Boolean, default=True)
    
    # Presenting concern
    chief_complaint = Column(Text, nullable=False)
    symptoms = Column(Text, nullable=False)
    onset_duration = Column(String, nullable=True)
    severity = Column(String, nullable=True)
    symptom_progression = Column(String, nullable=True)
    
    # History
    medical_history = Column(Text, nullable=True)
    medications = Column(Text, nullable=True)
    allergies = Column(Text, nullable=True)
    
    # Vitals (JSON structure with temp, hr, bp, rr, spo2, measurement_time, source)
    vitals = Column(JSON, nullable=True)
    
    # Inferred/Extracted & Safety Data
    extracted_facts = Column(JSON, nullable=True)
    missing_facts = Column(JSON, nullable=True)
    safety_flags = Column(JSON, nullable=True)
    
    is_demo = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    executions = relationship("AgentExecution", back_populates="case", cascade="all, delete-orphan")
    reports = relationship("Report", back_populates="case", cascade="all, delete-orphan")
    audit_events = relationship("AuditEvent", back_populates="case", cascade="all, delete-orphan")

class AgentExecution(Base):
    __tablename__ = "agent_executions"

    id = Column(String, primary_key=True, default=generate_uuid)
    case_id = Column(String, ForeignKey("cases.id"), nullable=False, index=True)
    agent_name = Column(String, nullable=False, index=True) # Agent A, B, C, D, E, F
    step_name = Column(String, nullable=False)
    status = Column(String, default="PENDING") # PENDING, RUNNING, COMPLETED, FAILED, ESCALATED
    start_time = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    end_time = Column(DateTime, nullable=True)
    duration_ms = Column(Float, default=0.0)
    
    input_payload = Column(JSON, nullable=True)
    output_payload = Column(JSON, nullable=True)
    evidence_used = Column(JSON, nullable=True)
    confidence_score = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    case = relationship("Case", back_populates="executions")

class EvidenceChunk(Base):
    __tablename__ = "evidence_chunks"

    id = Column(String, primary_key=True, default=generate_uuid)
    document_title = Column(String, nullable=False)
    source_identifier = Column(String, nullable=False, index=True) # e.g. ESI_HANDBOOK_V4, PUBMED_3840, NIH_GUIDELINE
    section = Column(String, nullable=True)
    content = Column(Text, nullable=False)
    publication_date = Column(String, nullable=True)
    chunk_metadata = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

class KnowledgeDocument(Base):
    """Tracks documents uploaded to the RAG knowledge base (Phase 6)."""
    __tablename__ = "knowledge_documents"

    id = Column(String, primary_key=True, default=generate_uuid)
    filename = Column(String, nullable=False)
    document_title = Column(String, nullable=False)
    publisher = Column(String, nullable=True)
    publication_date = Column(String, nullable=True)   # YYYY-MM-DD or YYYY
    source_url = Column(String, nullable=True)
    document_type = Column(String, default="UPLOADED")  # UPLOADED, CLINICAL_GUIDELINE, WHO_GUIDELINE, etc.
    file_type = Column(String, default="pdf")          # pdf, txt
    file_size = Column(Integer, default=0)
    page_count = Column(Integer, default=0)
    total_words = Column(Integer, default=0)
    total_chunks = Column(Integer, default=0)
    chunk_size = Column(Integer, default=400)
    overlap = Column(Integer, default=80)
    source_identifier = Column(String, nullable=True, index=True)
    content_hash = Column(String, nullable=True)
    ingest_status = Column(String, default="PROCESSED")  # PROCESSING, PROCESSED, ERROR
    ingest_error = Column(Text, nullable=True)
    ingest_metadata = Column(JSON, nullable=True)        # heuristics + misc
    uploaded_by = Column(String, nullable=True)          # user ID or "system"
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Report(Base):
    __tablename__ = "reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    case_id = Column(String, ForeignKey("cases.id"), nullable=False, index=True)
    version = Column(Integer, default=1)
    title = Column(String, nullable=False)
    summary = Column(Text, nullable=False)
    
    patient_reported_symptoms = Column(Text, nullable=True)
    vitals_summary = Column(Text, nullable=True)
    missing_information = Column(JSON, nullable=True)
    
    triage_recommendation = Column(String, nullable=False) # e.g. ESI Level 2 - Emergent
    esi_level = Column(Integer, nullable=True)
    rationale = Column(Text, nullable=False)
    
    evidence_citations = Column(JSON, nullable=True) # list of {chunk_id, claim, support_status, title, snippet}
    safety_findings = Column(JSON, nullable=True) # list of red flags & rules
    
    verification_status = Column(String, default="VERIFIED") # VERIFIED, PARTIALLY_SUPPORTED, UNVERIFIED, CONTRADICTED
    review_status = Column(String, default="DRAFT", index=True) # DRAFT, AWAITING_REVIEW, APPROVED, REJECTED, OVERRIDDEN
    structured_sections = Column(JSON, nullable=True) # Phase 8 structured sections A-I
    
    disclaimer = Column(String, default="CLINICAL DECISION SUPPORT SYSTEM — LICENSED CLINICIAN VERIFICATION & SIGN-OFF REQUIRED")
    
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    case = relationship("Case", back_populates="reports")
    reviews = relationship("ClinicianReview", back_populates="report", cascade="all, delete-orphan")

class ClinicianReview(Base):
    __tablename__ = "clinician_reviews"

    id = Column(String, primary_key=True, default=generate_uuid)
    report_id = Column(String, ForeignKey("reports.id"), nullable=False, index=True)
    case_id = Column(String, ForeignKey("cases.id"), nullable=False, index=True)
    reviewer_id = Column(String, nullable=False)
    reviewer_name = Column(String, nullable=False)
    
    decision = Column(String, nullable=False) # APPROVE, MODIFY, REJECT, OVERRIDE
    override_esi_level = Column(Integer, nullable=True)
    override_reason = Column(Text, nullable=True)
    review_notes = Column(Text, nullable=True)
    
    reviewed_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    
    report = relationship("Report", back_populates="reviews")

class AuditEvent(Base):
    __tablename__ = "audit_events"

    id = Column(String, primary_key=True, default=generate_uuid)
    case_id = Column(String, ForeignKey("cases.id"), nullable=True, index=True)
    event_type = Column(String, nullable=False, index=True) # CASE_CREATED, AGENT_STEP, SAFETY_GATE, VERIFICATION, CLINICIAN_REVIEW, REPORT_EXPORT
    actor = Column(String, nullable=False) # System / Agent / Clinician name
    description = Column(Text, nullable=False)
    event_data = Column(JSON, nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    case = relationship("Case", back_populates="audit_events")

class EvaluationExperiment(Base):
    __tablename__ = "evaluation_experiments"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    baseline_type = Column(String, nullable=False) 
    # A: Deterministic Rules, B: Single-LLM, C: LLM + RAG, D: Multi-Agent, E: Multi-Agent + Critic, F: Full Pipeline (Safety + Critic + Escalation)
    
    dataset_name = Column(String, default="ESI Handbook 60-Vignette Benchmark")
    status = Column(String, default="COMPLETED") # RUNNING, COMPLETED, FAILED
    metrics_summary = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    runs = relationship("EvaluationRun", back_populates="experiment", cascade="all, delete-orphan")

class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    experiment_id = Column(String, ForeignKey("evaluation_experiments.id"), nullable=False, index=True)
    case_id = Column(String, nullable=True)
    
    target_esi = Column(Integer, nullable=False)
    predicted_esi = Column(Integer, nullable=False)
    is_exact_match = Column(Boolean, nullable=False)
    is_within_one = Column(Boolean, nullable=False)
    is_undertriage = Column(Boolean, nullable=False)
    is_overtriage = Column(Boolean, nullable=False)
    
    latency_ms = Column(Float, default=0.0)
    cost_usd = Column(Float, default=0.0)
    supported_claims_ratio = Column(Float, default=1.0)
    
    details = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiment = relationship("EvaluationExperiment", back_populates="runs")

class SystemSetting(Base):
    __tablename__ = "system_settings"

    id = Column(String, primary_key=True, default=generate_uuid)
    category = Column(String, nullable=False, index=True)
    key = Column(String, nullable=False, index=True)
    value = Column(JSON, nullable=False)
    is_secret = Column(Boolean, default=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

class ResearchDocument(Base):
    __tablename__ = "research_documents"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)
    filename = Column(String, nullable=False)
    title = Column(String, nullable=False)
    file_type = Column(String, default="pdf") # pdf, image_scan, camera_scan
    file_path = Column(String, nullable=False)
    file_size = Column(Integer, default=0)
    page_count = Column(Integer, default=1)
    ocr_applied = Column(Boolean, default=False)
    status = Column(String, default="PROCESSED") # UPLOADED, PROCESSING, PROCESSED, ERROR
    extracted_text = Column(Text, nullable=True)
    page_data = Column(JSON, nullable=True) # list of {page_number, text, word_count, equations_count}
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    analyses = relationship("ResearchAnalysis", back_populates="document", cascade="all, delete-orphan")

class ResearchAnalysis(Base):
    __tablename__ = "research_analyses"

    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("research_documents.id"), nullable=False, index=True)
    objectives = Column(Text, nullable=True)
    methodology = Column(Text, nullable=True)
    gbm_models = Column(JSON, nullable=True) # [{name, description, architecture, hyperparams}]
    xai_techniques = Column(JSON, nullable=True) # [{name, type, role, formulation, rationale}]
    equations = Column(JSON, nullable=True) # [{id, name, latex, explanation, variables, page_ref}]
    datasets = Column(JSON, nullable=True) # [{name, sample_size, feature_count, target, class_ratio}]
    evaluation_metrics = Column(JSON, nullable=True) # [{metric, value, confidence_interval, baseline_comparison}]
    results = Column(Text, nullable=True)
    limitations = Column(Text, nullable=True)
    verified_findings = Column(JSON, nullable=True) # [{id, claim, page_ref, section_ref, evidence_quote, is_verified: true}]
    research_gaps = Column(JSON, nullable=True) # [{id, gap_title, description, page_ref, is_ai_suggested: true, confidence, proposed_methodology}]
    tables = Column(JSON, nullable=True) # [{table_number, title, page_ref, headers, rows}]
    charts = Column(JSON, nullable=True) # [{chart_number, title, caption, page_ref, chart_type}]
    references = Column(JSON, nullable=True) # [{id, citation_num, authors, title, year, venue, url}]
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    document = relationship("ResearchDocument", back_populates="analyses")

class GBMExperiment(Base):
    __tablename__ = "gbm_experiments"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)
    name = Column(String, nullable=False)
    dataset_name = Column(String, nullable=False)
    sample_count = Column(Integer, default=0)
    feature_count = Column(Integer, default=0)
    feature_names = Column(JSON, nullable=True)
    target_name = Column(String, default="outcome")
    baseline_hyperparameters = Column(JSON, nullable=True)
    tuned_hyperparameters = Column(JSON, nullable=True)
    baseline_metrics = Column(JSON, nullable=True) # {accuracy, precision, recall, f1, auroc}
    tuned_metrics = Column(JSON, nullable=True)
    metrics_delta = Column(JSON, nullable=True)
    confusion_matrix_baseline = Column(JSON, nullable=True)
    confusion_matrix_tuned = Column(JSON, nullable=True)
    shap_feature_importance = Column(JSON, nullable=True) # [{feature, mean_abs_shap, rank, std_dev}]
    shap_beeswarm_data = Column(JSON, nullable=True) # sample points for visualizer
    sample_explanations = Column(JSON, nullable=True) # patient level SHAP & LIME
    status = Column(String, default="COMPLETED")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

class ExportedReport(Base):
    __tablename__ = "exported_reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=True, index=True)
    document_id = Column(String, ForeignKey("research_documents.id"), nullable=True)
    experiment_id = Column(String, ForeignKey("gbm_experiments.id"), nullable=True)
    title = Column(String, nullable=False)
    report_type = Column(String, nullable=False) # RESEARCH_SCAN, GBM_EXPERIMENT, COMPREHENSIVE
    format = Column(String, nullable=False) # PDF, EXCEL
    file_path = Column(String, nullable=False)
    file_size = Column(Integer, default=0)
    filename = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

