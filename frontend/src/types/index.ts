export interface Vitals {
  temperature?: number;
  temp_unit?: string;
  heart_rate?: number;
  systolic_bp?: number;
  diastolic_bp?: number;
  respiratory_rate?: number;
  spo2?: number;
  measurement_time?: string;
  measurement_source?: string;
}

export interface IntakePayload {
  patient_age?: string;
  patient_gender?: string;
  language?: string;
  encounter_type?: string;
  consent_given?: boolean;
  chief_complaint: string;
  symptoms: string;
  onset_duration?: string;
  severity?: string;
  symptom_progression?: string;
  medical_history?: string;
  medications?: string;
  allergies?: string;
  vitals?: Vitals;
}

export interface SafetyFlag {
  rule_id: string;
  rule_name: string;
  severity: string;
  reason: string;
  action?: string;
}

export interface CaseData {
  id: string;
  case_number: string;
  status: string; // SUBMITTED, IN_PROGRESS, AWAITING_REVIEW, APPROVED, REJECTED, ESCALATED
  priority: string; // LOW, MEDIUM, HIGH, URGENT, EMERGENCY
  esi_level?: number;
  patient_age?: string;
  patient_gender?: string;
  language?: string;
  encounter_type?: string;
  consent_given?: boolean;
  chief_complaint: string;
  symptoms: string;
  onset_duration?: string;
  severity?: string;
  symptom_progression?: string;
  medical_history?: string;
  medications?: string;
  allergies?: string;
  vitals?: Vitals;
  extracted_facts?: Record<string, any>;
  missing_facts?: string[];
  safety_flags?: SafetyFlag[];
  is_demo?: boolean;
  created_at: string;
  updated_at: string;
}

export interface Citation {
  chunk_id: string;
  source_title: string;
  source_identifier: string;
  claim: string;
  passage_snippet: string;
  support_status: string; // SUPPORTED, PARTIALLY_SUPPORTED, UNVERIFIED, CONTRADICTED
}

export interface ClinicalReport {
  id: string;
  case_id: string;
  version: number;
  title: string;
  summary: string;
  patient_reported_symptoms?: string;
  vitals_summary?: string;
  missing_information?: string[];
  triage_recommendation: string;
  esi_level?: number;
  rationale: string;
  evidence_citations?: Citation[];
  safety_findings?: SafetyFlag[];
  verification_status: string; // VERIFIED, PARTIALLY_SUPPORTED, UNVERIFIED, CONTRADICTED
  review_status: string; // DRAFT, AWAITING_REVIEW, APPROVED, REJECTED, OVERRIDDEN
  structured_sections?: Record<string, any>;
  disclaimer: string;
  created_at: string;
  updated_at: string;
}

export interface AgentExecution {
  id: string;
  case_id: string;
  agent_name: string;
  step_name: string;
  status: string;
  start_time: string;
  end_time?: string;
  duration_ms: number;
  input_payload?: Record<string, any>;
  output_payload?: Record<string, any>;
  evidence_used?: any[];
  confidence_score?: number;
  error_message?: string;
  created_at: string;
}

export interface ClinicianReviewPayload {
  decision: 'APPROVE' | 'MODIFY' | 'REJECT' | 'OVERRIDE';
  override_esi_level?: number;
  override_reason?: string;
  review_notes?: string;
}

export interface AuditEvent {
  id: string;
  case_id?: string;
  event_type: string;
  actor: string;
  description: string;
  event_data?: Record<string, any>;
  timestamp: string;
}

export interface EvidenceChunk {
  id: string;
  document_title: string;
  source_identifier: string;
  section?: string;
  content: string;
  publication_date?: string;
  score?: number;
}

export interface DashboardSummary {
  metrics: {
    total_cases: number;
    cases_awaiting_review: number;
    completed_assessments: number;
    reports_awaiting_approval: number;
    agent_executions_count: number;
    evidence_chunks_count: number;
  };
  esi_distribution: Record<string, number>;
  recent_activity: AuditEvent[];
}

export interface EvaluationResult {
  experiment_id: string;
  name: string;
  baseline_type: string;
  total_cases: number;
  exact_match_accuracy: number;
  within_one_accuracy: number;
  under_triage_rate: number;
  over_triage_rate: number;
  high_risk_sensitivity: number;
  supported_claims_ratio: number;
  mean_latency_ms: number;
  estimated_cost_usd: number;
  confusion_matrix: Record<string, Record<string, number>>;
}

export interface IntegrationStatus {
  llm_provider: {
    name: string;
    status: string;
    model: string;
  };
  database: {
    type: string;
    status: string;
    total_cases_stored: number;
  };
  vector_store: {
    type: string;
    status: string;
    chunks_count: number;
  };
  system_version: string;
  mode: string;
}

export interface SystemSettingsMap {
  profile: {
    full_name: string;
    email: string;
    role: string;
    department: string;
    institution: string;
    license_number: string;
  };
  appearance: {
    theme: string;
    density: string;
    font_family: string;
    show_breadcrumbs: boolean;
    show_keyboard_shortcuts: boolean;
  };
  ai_models: {
    provider: string;
    active_model: string;
    temperature: number;
    max_tokens: number;
    context_window: number;
    streaming_enabled: boolean;
    api_key?: string;
  };
  agents: {
    agent_a_enabled: boolean;
    agent_b_enabled: boolean;
    agent_c_enabled: boolean;
    agent_d_enabled: boolean;
    agent_e_enabled: boolean;
    agent_f_enabled: boolean;
    max_retries: number;
    confidence_threshold: number;
  };
  rag: {
    corpus_name: string;
    top_k: number;
    min_similarity: number;
    chunk_size: number;
    chunk_overlap: number;
    hybrid_search: boolean;
  };
  triage_safety: {
    deterministic_gate_active: boolean;
    mandatory_high_risk_escalation: boolean;
    acs_chest_pain_protocol: boolean;
    hypoxia_threshold: number;
    severe_hypoxia_threshold: number;
    require_physician_override_reason: boolean;
  };
  database: {
    database_type: string;
    backup_frequency: string;
    audit_retention_days: number;
    data_minimization: boolean;
  };
  security: {
    session_timeout_minutes: number;
    deidentification_mode: boolean;
    restrict_raw_phi: boolean;
    redact_patient_identifiers: boolean;
    mask_api_keys: boolean;
  };
  notifications: {
    alert_on_esi_1_2: boolean;
    email_digest: string;
    slack_webhook: string;
    notify_on_agent_disagreement: boolean;
  };
  integrations: {
    hl7_fhir_gateway: string;
    pacs_dicom_bridge: string;
    pubmed_mesh_sync: string;
    ehr_sandbox: string;
  };
  system_status: {
    version: string;
    build_date: string;
    environment: string;
    architecture: string;
  };
}

export interface ResearchPageData {
  page_number: number;
  text: string;
  word_count: number;
  equations_count: number;
  has_tables: boolean;
  image_path?: string;
}

export interface ResearchDocument {
  id: string;
  filename: string;
  title: string;
  file_type: string;
  file_path: string;
  file_size: number;
  page_count: number;
  ocr_applied: boolean;
  status: string;
  extracted_text?: string;
  page_data?: ResearchPageData[];
  created_at: string;
}

export interface ExtractedEquation {
  id: string;
  name: string;
  latex: string;
  explanation: string;
  variables: string;
  page_ref: string;
}

export interface VerifiedFinding {
  id: string;
  claim: string;
  page_ref: string;
  section_ref: string;
  evidence_quote: string;
  verification_status: string;
}

export interface ResearchGap {
  id: string;
  gap_title: string;
  description: string;
  page_ref: string;
  is_ai_suggested: boolean;
  confidence: number;
  proposed_methodology: string;
}

export interface ExtractedTable {
  table_number: string;
  title: string;
  page_ref: string;
  headers: string[];
  rows: string[][];
}

export interface ExtractedChart {
  chart_number: string;
  title: string;
  caption: string;
  page_ref: string;
  chart_type: string;
}

export interface ReferenceCitation {
  id: string;
  citation_num: number;
  authors: string;
  title: string;
  year: number;
  venue: string;
  url?: string;
}

export interface ResearchAnalysis {
  id: string;
  document_id: string;
  objectives?: string;
  methodology?: string;
  gbm_models?: Array<{
    name: string;
    description: string;
    architecture: string;
    hyperparams?: Record<string, any>;
  }>;
  xai_techniques?: Array<{
    name: string;
    type: string;
    role: string;
    formulation?: string;
    rationale?: string;
  }>;
  equations?: ExtractedEquation[];
  datasets?: Array<{
    name: string;
    sample_size: string;
    feature_count: string;
    target: string;
    class_ratio: string;
  }>;
  evaluation_metrics?: Array<{
    metric: string;
    value: string;
    confidence_interval?: string;
    baseline_comparison?: string;
  }>;
  results?: string;
  limitations?: string;
  verified_findings?: VerifiedFinding[];
  research_gaps?: ResearchGap[];
  tables?: ExtractedTable[];
  charts?: ExtractedChart[];
  references?: ReferenceCitation[];
  created_at: string;
}

export interface SHAPFeature {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  direction: string;
  relative_importance_pct: number;
}

export interface SHAPBeeswarmPoint {
  feature: string;
  sample_id: number;
  shap_value: number;
  normalized_value: number;
  raw_value: number;
}

export interface LIMERule {
  rule: string;
  weight: number;
  impact: string;
}

export interface SampleExplanation {
  patient_id: string;
  clinical_category: string;
  predicted_risk_probability: number;
  true_label: number;
  patient_features: Record<string, number>;
  lime_rules: LIMERule[];
  top_shap_contributions: Array<{
    feature: string;
    value: number;
    shap_contribution: number;
  }>;
}

export interface GBMExperiment {
  id: string;
  name: string;
  dataset_name: string;
  sample_count: number;
  feature_count: number;
  feature_names?: string[];
  target_name: string;
  baseline_hyperparameters?: Record<string, any>;
  tuned_hyperparameters?: Record<string, any>;
  baseline_metrics?: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    auroc: number;
  };
  tuned_metrics?: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    auroc: number;
  };
  metrics_delta?: {
    accuracy_delta_pct: number;
    precision_delta_pct: number;
    recall_delta_pct: number;
    f1_delta_pct: number;
    auroc_delta_pct: number;
  };
  confusion_matrix_baseline?: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  confusion_matrix_tuned?: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  shap_feature_importance?: SHAPFeature[];
  shap_beeswarm_data?: SHAPBeeswarmPoint[];
  sample_explanations?: SampleExplanation[];
  status: string;
  created_at: string;
}

export interface ExportedReport {
  id: string;
  title: string;
  report_type: string;
  format: 'PDF' | 'EXCEL';
  file_path: string;
  file_size: number;
  filename: string;
  created_at: string;
}

// Phase 6: Enhanced Evidence Types
export interface EvidenceItem {
  chunk_id: string;
  document_title: string;
  source_identifier: string;
  section?: string;
  snippet: string;
  publication_date?: string;
  publisher?: string;
  source_url?: string;
  document_type?: string;
  page_number?: number;
  relevance_score: number;
  relevance_percent: number;
  relevance_label: 'HIGH' | 'MODERATE' | 'LOW';
  citation?: string;
}

export interface EvidenceSearchResult {
  retrieval_status: 'SUFFICIENT' | 'LIMITED' | 'NO_EVIDENCE_FOUND' | 'ERROR';
  evidence_quality: string;
  evidence_count: number;
  results: EvidenceItem[];
  query_used: string;
  retrieval_backend: string;
  corpus_size: number;
}

export interface KnowledgeBaseStatus {
  is_indexed: boolean;
  total_chunks: number;
  uploaded_documents: number;
  embedding_backend: string;
  status: 'INDEXED' | 'NOT_INDEXED';
}

export interface KnowledgeDocumentItem {
  id: string;
  document_title: string;
  source_identifier?: string;
  publisher?: string;
  publication_date?: string;
  source_url?: string;
  document_type: string;
  ingest_status: string;
  file_type?: string;
  file_size?: number;
  page_count?: number;
  total_words?: number;
  total_chunks?: number;
  created_at?: string;
}

export interface KnowledgeDocumentList {
  total_documents: number;
  seeded_corpus: KnowledgeDocumentItem[];
  uploaded_documents: KnowledgeDocumentItem[];
}
