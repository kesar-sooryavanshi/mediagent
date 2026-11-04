import type {
  DashboardSummary, CaseData, IntakePayload, ClinicalReport,
  ClinicianReviewPayload, AuditEvent, EvidenceChunk,
  EvaluationResult, IntegrationStatus, SystemSettingsMap,
  EvidenceSearchResult, KnowledgeBaseStatus, KnowledgeDocumentList,
  ExportedReport
} from '../types';

const API_BASE = '/api';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
    ...options,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || `Request failed with status ${res.status}`);
  }

  return res.json();
}

export const api = {
  // Health & Integrations
  getHealth: () => fetchJson<{ status: string; service: string }>('/health'),
  getIntegrations: () => fetchJson<IntegrationStatus>('/v1/settings/integrations'),

  // Settings
  getAllSettings: () => fetchJson<SystemSettingsMap>('/v1/settings'),
  updateSettings: (category: string, settings: Record<string, any>) => fetchJson<{ message: string; updated_keys: string[] }>('/v1/settings', {
    method: 'POST',
    body: JSON.stringify({ category, settings }),
  }),
  resetSettings: (category?: string) => fetchJson<{ message: string }>('/v1/settings/reset', {
    method: 'POST',
    body: JSON.stringify({ category }),
  }),
  testConnection: (target: string) => fetchJson<{ target: string; status: string; latency_ms?: number; message: string }>('/v1/settings/test-connection', {
    method: 'POST',
    body: JSON.stringify({ target }),
  }),

  // Dashboard
  getDashboardSummary: () => fetchJson<DashboardSummary>('/v1/dashboard/summary'),

  // Cases
  getCases: (params?: { status?: string; priority?: string; esi_level?: number; q?: string }) => {
    const query = new URLSearchParams();
    if (params?.status) query.append('status', params.status);
    if (params?.priority) query.append('priority', params.priority);
    if (params?.esi_level) query.append('esi_level', params.esi_level.toString());
    if (params?.q) query.append('q', params.q);
    const queryStr = query.toString() ? `?${query.toString()}` : '';
    return fetchJson<CaseData[]>(`/v1/cases${queryStr}`);
  },
  getCaseById: (caseId: string) => fetchJson<CaseData>(`/v1/cases/${caseId}`),
  createCase: (data: IntakePayload) => fetchJson<CaseData>('/v1/cases', {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  updateCaseIntake: (caseId: string, data: IntakePayload) => fetchJson<{ message: string }>(`/v1/cases/${caseId}/intake`, {
    method: 'POST',
    body: JSON.stringify(data),
  }),
  deleteCase: (caseId: string) => fetchJson<{ message: string; deleted_id: string }>(`/v1/cases/${caseId}`, {
    method: 'DELETE',
  }),

  // AI Assessment Workflow
  runAssessment: (caseId: string) => fetchJson<{
    case_id: string;
    esi_level: number;
    report_id: string;
    verification_status: string;
    execution_logs: any[];
  }>(`/v1/cases/${caseId}/assessment`, {
    method: 'POST',
  }),

  // Evidence & RAG
  getCaseEvidence: (caseId: string) => fetchJson<{ case_id: string; evidence_results: EvidenceChunk[] }>(`/v1/cases/${caseId}/evidence`),
  searchEvidence: (query: string, topK: number = 6) => fetchJson<EvidenceSearchResult>(`/v1/evidence/search?query=${encodeURIComponent(query)}&top_k=${topK}`),

  // Knowledge Base (Phase 6)
  getKnowledgeStatus: () => fetchJson<KnowledgeBaseStatus>('/v1/knowledge/status'),
  listKnowledgeDocuments: () => fetchJson<KnowledgeDocumentList>('/v1/knowledge/documents'),
  deleteKnowledgeDocument: (docId: string) => fetchJson<{ message: string; chunks_removed: number }>(`/v1/knowledge/documents/${docId}`, { method: 'DELETE' }),
  uploadKnowledgeDocument: async (params: {
    file: File;
    document_title?: string;
    publisher?: string;
    publication_date?: string;
    source_url?: string;
    document_type?: string;
    chunk_size?: number;
    overlap?: number;
  }) => {
    const formData = new FormData();
    formData.append('file', params.file);
    if (params.document_title) formData.append('document_title', params.document_title);
    if (params.publisher) formData.append('publisher', params.publisher);
    if (params.publication_date) formData.append('publication_date', params.publication_date);
    if (params.source_url) formData.append('source_url', params.source_url);
    if (params.document_type) formData.append('document_type', params.document_type);
    if (params.chunk_size) formData.append('chunk_size', params.chunk_size.toString());
    if (params.overlap) formData.append('overlap', params.overlap.toString());
    const res = await fetch(`${API_BASE}/v1/knowledge/upload`, { method: 'POST', body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Upload failed');
    }
    return res.json();
  },

  // Reports & Reviews
  getCaseReports: (caseId: string) => fetchJson<ClinicalReport[]>(`/v1/cases/${caseId}/reports`),
  getReportById: (reportId: string) => fetchJson<ClinicalReport>(`/v1/reports/${reportId}`),
  verifyReport: (reportId: string) => fetchJson<any>(`/v1/reports/${reportId}/verify`, { method: 'POST' }),
  submitReview: (reportId: string, payload: ClinicianReviewPayload) => fetchJson<any>(`/v1/reports/${reportId}/review`, {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  generateCaseReport: (caseId: string) => fetchJson<ClinicalReport>(`/v1/cases/${caseId}/reports/generate`, { method: 'POST' }),
  exportCaseReportPdf: (caseId: string) => fetchJson<ExportedReport>(`/v1/cases/${caseId}/reports/export/pdf`, { method: 'POST' }),
  exportCaseReportDocx: (caseId: string) => fetchJson<any>(`/v1/cases/${caseId}/reports/export/docx`, { method: 'POST' }),
  getCaseReportHistory: (caseId: string) => fetchJson<{ case_id: string; reports: ClinicalReport[]; exports: any[] }>(`/v1/cases/${caseId}/reports/history`),

  // Phase 7: Multi-Agent Consensus & Clinician Sign-off
  getCaseConsensus: (caseId: string) => fetchJson<any>(`/v1/cases/${caseId}/consensus`),
  submitCaseReview: (caseId: string, payload: {
    status: string;
    reviewer_name?: string;
    clinician_esi?: number;
    override_reason?: string;
    clinical_notes?: string;
  }) => fetchJson<any>(`/v1/cases/${caseId}/review`, {
    method: 'POST',
    body: JSON.stringify(payload),
  }),

  // Activity & Audit Timeline
  getCaseActivity: (caseId: string) => fetchJson<{ case_id: string; agent_executions: any[]; audit_events: AuditEvent[] }>(`/v1/cases/${caseId}/activity`),
  getAllActivity: () => fetchJson<AuditEvent[]>('/v1/activity/all'),
  getAgentsStatus: () => fetchJson<{ agents: any[]; recent_executions: any[] }>('/v1/agents/status'),

  // Research Evaluation Lab
  runEvaluation: (baselineType: string) => fetchJson<EvaluationResult>('/v1/evaluations', {
    method: 'POST',
    body: JSON.stringify({ baseline_type: baselineType }),
  }),
  listEvaluations: () => fetchJson<any[]>('/v1/evaluations'),

  // Research Scanner & Paper Analysis
  scanResearchPdf: async (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE}/v1/research/scan/pdf`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to scan research PDF');
    }
    return res.json();
  },
  scanCameraPages: async (title: string, files: File[]) => {
    const formData = new FormData();
    formData.append('title', title);
    files.forEach((f) => formData.append('files', f));
    const res = await fetch(`${API_BASE}/v1/research/scan/camera`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Failed to process camera scan');
    }
    return res.json();
  },
  getResearchDocuments: () => fetchJson<any[]>('/v1/research/documents'),
  getResearchDocument: (docId: string) => fetchJson<any>(`/v1/research/documents/${docId}`),
  getResearchAnalysis: (docId: string) => fetchJson<any>(`/v1/research/documents/${docId}/analysis`),
  deleteResearchDocument: (docId: string) => fetchJson<{ message: string; id: string }>(`/v1/research/documents/${docId}`, {
    method: 'DELETE',
  }),

  // GBM + XAI Lab
  trainGBM: (payload: {
    name?: string;
    dataset_name?: string;
    n_estimators?: number;
    learning_rate?: number;
    max_depth?: number;
    subsample?: number;
    optimize_hyperparams?: boolean;
  }) => fetchJson<any>('/v1/gbm/train', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  getGBMExperiments: () => fetchJson<any[]>('/v1/gbm/experiments'),
  getGBMExperiment: (expId: string) => fetchJson<any>(`/v1/gbm/experiments/${expId}`),

  // Report Export (PDF & Excel)
  exportPdfReport: (payload: { document_id?: string; experiment_id?: string }) => fetchJson<any>('/v1/reports/export/pdf', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  exportExcelReport: (payload: { document_id?: string; experiment_id?: string }) => fetchJson<any>('/v1/reports/export/excel', {
    method: 'POST',
    body: JSON.stringify(payload),
  }),
  getReportDownloadUrl: (reportId: string) => `${API_BASE}/v1/reports/download/${reportId}`,
};

