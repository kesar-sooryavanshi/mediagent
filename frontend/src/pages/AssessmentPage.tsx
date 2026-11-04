import React, { useEffect, useState } from 'react';
import {
  Cpu, Activity, ShieldAlert,
  ArrowRight, BookOpen, FileText, Sparkles, RefreshCw, Layers,
  AlertTriangle, CheckCircle2, AlertCircle
} from 'lucide-react';
import { api } from '../services/api';
import type { CaseData } from '../types';

interface AssessmentPageProps {
  selectedCaseId?: string;
  onNavigate: (tab: string, caseId?: string) => void;
}

export const AssessmentPage: React.FC<AssessmentPageProps> = ({ selectedCaseId, onNavigate }) => {
  const [cases, setCases] = useState<CaseData[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>(selectedCaseId || '');
  const [caseData, setCaseData] = useState<CaseData | null>(null);
  const [assessmentResult, setAssessmentResult] = useState<any>(null);
  const [executing, setExecuting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadCases();
  }, []);

  useEffect(() => {
    if (selectedCaseId) {
      setActiveCaseId(selectedCaseId);
      loadCaseDetails(selectedCaseId);
    }
  }, [selectedCaseId]);

  const loadCases = async () => {
    try {
      const list = await api.getCases();
      setCases(list);
      if (!activeCaseId && list.length > 0) {
        setActiveCaseId(list[0].id);
        loadCaseDetails(list[0].id);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load cases');
    }
  };

  const loadCaseDetails = async (cId: string) => {
    try {
      const data = await api.getCaseById(cId);
      setCaseData(data);
      const activity = await api.getCaseActivity(cId);
      if (activity.agent_executions && activity.agent_executions.length > 0) {
        setAssessmentResult({
          esi_level: data.esi_level,
          execution_logs: activity.agent_executions
        });
      } else {
        setAssessmentResult(null);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load case details');
    }
  };

  const handleRunAssessment = async () => {
    if (!activeCaseId) return;
    try {
      setExecuting(true);
      setError(null);
      const res = await api.runAssessment(activeCaseId);
      setAssessmentResult(res);
      await loadCaseDetails(activeCaseId);
    } catch (err: any) {
      setError(err.message || 'Failed to run multi-agent assessment.');
    } finally {
      setExecuting(false);
    }
  };

  const getEsiBadge = (esi?: number) => {
    if (!esi) return <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-500 border border-slate-200 font-mono text-xs">ESI Pending</span>;
    const colors: Record<number, string> = {
      1: 'bg-red-50 text-red-600 border-red-200',
      2: 'bg-amber-50 text-amber-600 border-amber-200',
      3: 'bg-yellow-50 text-yellow-600 border-yellow-200',
      4: 'bg-sky-50 text-sky-600 border-sky-200',
      5: 'bg-emerald-50 text-emerald-600 border-emerald-200',
    };
    return (
      <span className={`px-2 py-0.5 rounded border text-xs font-mono font-semibold ${colors[esi] || 'bg-slate-100 text-slate-700'}`}>
        ESI Level {esi}
      </span>
    );
  };

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Case Selector Header */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <Cpu className="w-5 h-5 text-slate-400" />
            AI Multi-Agent Assessment Engine
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Orchestrated 6-agent workflow: Schema Extraction → Vector RAG → Acuity Reasoning → Safety Rules → Verification Audit → Report Draft
          </p>
        </div>

        <div className="flex items-center gap-3 w-full md:w-auto">
          <select
            value={activeCaseId}
            onChange={(e) => {
              setActiveCaseId(e.target.value);
              loadCaseDetails(e.target.value);
            }}
            disabled={cases.length === 0}
            className="gh-input max-w-xs text-xs font-mono disabled:opacity-60"
          >
            {cases.length === 0 ? (
              <option value="">No active cases in registry</option>
            ) : (
              cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.case_number} — {c.chief_complaint.substring(0, 30)}...
                </option>
              ))
            )}
          </select>

          <button
            onClick={handleRunAssessment}
            disabled={executing || !activeCaseId}
            className="gh-btn-primary text-xs flex items-center gap-1.5 shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${executing ? 'animate-spin' : ''}`} />
            {executing ? 'Executing 6 Agents...' : 'Execute Workflow'}
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {cases.length === 0 && (
        <div className="gh-card p-10 text-center space-y-3">
          <p className="text-sm font-semibold text-slate-900">Case Registry is Empty</p>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            No synthetic or demo cases are loaded. Start by registering a real patient intake to execute the 6-agent clinical assessment pipeline.
          </p>
          <button
            onClick={() => onNavigate('intake')}
            className="gh-btn-primary text-xs inline-flex items-center gap-1.5"
          >
            <span>Register New Patient Intake</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Active Case Banner */}
      {caseData && (
        <div className="bg-white border border-slate-200 p-5 rounded-xl shadow-sm space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-3">
              <span className="font-mono text-xs font-bold text-slate-900">{caseData.case_number}</span>
              <span className="text-[11px] px-2 py-0.5 rounded bg-slate-100 text-slate-500 border border-slate-200 font-mono">
                Status: {caseData.status}
              </span>
              {getEsiBadge(caseData.esi_level)}
            </div>
            <button
              onClick={() => onNavigate('review', caseData.id)}
              className="gh-btn-secondary text-xs flex items-center gap-1.5"
            >
              <span>Clinician Review Queue</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs pt-1">
            <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <p className="text-slate-500 font-medium text-[11px]">Chief Complaint</p>
              <p className="text-slate-900 font-semibold mt-0.5">{caseData.chief_complaint}</p>
            </div>
            <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <p className="text-slate-500 font-medium text-[11px]">Demographics & History</p>
              <p className="text-slate-700 mt-0.5">{caseData.patient_age}yo {caseData.patient_gender} • {caseData.medical_history || 'No prior conditions'}</p>
            </div>
            <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <p className="text-slate-500 font-medium text-[11px]">Vitals Recorded</p>
              <p className="text-slate-700 mt-0.5 font-mono text-[11px]">
                {caseData.vitals ? `HR:${caseData.vitals.heart_rate || 'N/A'} BP:${caseData.vitals.systolic_bp || 'N/A'}/${caseData.vitals.diastolic_bp || 'N/A'} SpO2:${caseData.vitals.spo2 || 'N/A'}%` : 'No vitals'}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* State Machine Workflow Diagram */}
      <div className="gh-card p-5 space-y-3">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <Layers className="w-4 h-4 text-slate-400" />
          LangGraph Multi-Agent Execution State Machine
        </h3>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2 text-xs">
          {[
            { step: 'Agent A', title: 'Intake Extract', desc: 'OLDCARTS facts' },
            { step: 'Agent D', title: 'RAG Retrieval', desc: 'ESI & AHA guidelines' },
            { step: 'Agent B', title: 'Triage Acuity', desc: 'ESI 1-5 reasoning' },
            { step: 'Agent C', title: 'Safety Gate', desc: 'Deterministic rules' },
            { step: 'Agent E', title: 'Critic Audit', desc: 'Claim verification' },
            { step: 'Agent F', title: 'Report Draft', desc: 'Evidence grounded' },
          ].map((item, idx) => (
            <div key={idx} className="p-2.5 rounded-lg bg-slate-50 border border-slate-100 text-center space-y-1">
              <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-200 text-slate-700">
                {item.step}
              </span>
              <p className="font-semibold text-[11px] text-slate-900">{item.title}</p>
              <p className="text-[10px] text-slate-500">{item.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Execution Results List */}
      <div className="space-y-4">
        <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <Activity className="w-4 h-4 text-slate-400" />
          Agent Execution Trace & Structured Outputs
        </h3>

        {!assessmentResult || !assessmentResult.execution_logs || assessmentResult.execution_logs.length === 0 ? (
          <div className="gh-card p-8 text-center space-y-2">
            <Sparkles className="w-6 h-6 text-slate-400 mx-auto animate-pulse" />
            <p className="text-xs font-semibold text-slate-900">No agent executions recorded yet for this case.</p>
            <p className="text-[11px] text-slate-500">Click "Execute Workflow" above to run the 6-agent triage pipeline.</p>
          </div>
        ) : (
          <div className="space-y-4">
            {assessmentResult.execution_logs.map((log: any, index: number) => {
              const payload = log.output_payload || {};
              return (
                <div key={log.id || index} className="gh-card p-5 space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <div className="flex items-center gap-2.5">
                      <span className="w-5 h-5 rounded-full bg-sky-100 border border-sky-200 text-sky-700 flex items-center justify-center font-mono text-[10px] font-bold">
                        {index + 1}
                      </span>
                      <h4 className="font-semibold text-xs text-slate-900">{log.agent_name}</h4>
                      <span className="text-[11px] font-mono text-slate-500">({log.step_name})</span>
                    </div>

                    <div className="flex items-center gap-2.5 text-[11px]">
                      <span className="font-mono text-slate-400">{log.duration_ms} ms</span>
                      <span className="px-2 py-0.2 rounded bg-emerald-50 text-emerald-600 border border-emerald-200 font-mono text-[10px]">
                        {log.status}
                      </span>
                    </div>
                  </div>

                  {/* Agent Output Rendering */}
                  <div className="text-xs space-y-3">
                    {/* Agent A Output */}
                    {payload.extracted_facts && (
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 p-3 bg-slate-50 rounded-lg border border-slate-100">
                        <div>
                          <p className="font-semibold text-slate-900">Extracted Facts:</p>
                          <ul className="list-disc list-inside text-slate-500 space-y-0.5 mt-1 text-[11px]">
                            <li>Character: {payload.extracted_facts.character}</li>
                            <li>Onset: {payload.extracted_facts.onset}</li>
                            <li>Radiation: {payload.extracted_facts.location}</li>
                          </ul>
                        </div>
                        <div>
                          <p className="font-semibold text-amber-600">Missing Information:</p>
                          {payload.missing_facts && payload.missing_facts.length > 0 ? (
                            <ul className="list-disc list-inside text-amber-600 space-y-0.5 mt-1 text-[11px]">
                              {payload.missing_facts.map((m: string, i: number) => <li key={i}>{m}</li>)}
                            </ul>
                          ) : <p className="text-slate-400 text-[11px]">None detected</p>}
                        </div>
                      </div>
                    )}

                    {/* Agent B Output: ESI Reasoning & Standalone XGBoost ML Prediction */}
                    {payload.recommended_esi !== undefined && (
                      <div className="space-y-3">
                        {/* Guideline-Based Rule Assessment */}
                        <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 space-y-1.5">
                          <div className="flex items-center justify-between flex-wrap gap-2">
                            <div className="flex items-center gap-2.5">
                              <span className="font-bold text-xs text-slate-900">Clinical Guideline Assessment: ESI Level {payload.recommended_esi}</span>
                              <span className="text-[10px] bg-slate-200 text-slate-700 px-1.5 py-0.2 rounded font-mono">
                                Guideline Confidence: {Math.round((payload.confidence_score || 0.9) * 100)}%
                              </span>
                            </div>
                            <span className="text-[10px] px-2 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200 font-semibold font-mono">
                              Priority: {payload.priority}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-600 leading-relaxed">{payload.rationale}</p>
                        </div>

                        {/* Standalone Calibrated XGBoost ML Triage Model Assessment */}
                        {payload.ml_model_prediction && (
                          <div className={`p-4 rounded-xl border text-xs space-y-3 ${
                            payload.ml_model_prediction.status === 'SUCCESS'
                              ? payload.ml_model_prediction.predicted_class === 1
                                ? 'bg-red-50/70 border-red-200 text-red-950'
                                : 'bg-sky-50/70 border-sky-200 text-sky-950'
                              : 'bg-amber-50/80 border-amber-200 text-amber-950'
                          }`}>
                            <div className="flex items-center justify-between flex-wrap gap-2 border-b border-black/5 pb-2.5">
                              <div className="flex items-center gap-2">
                                <Cpu className="w-4 h-4 text-slate-700" />
                                <span className="font-bold text-xs text-slate-900 tracking-tight">
                                  Trained XGBoost ML Triage Model ({payload.ml_model_prediction.model_name || 'XGBoost'})
                                </span>
                                <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-white/80 border border-slate-200 text-slate-600">
                                  v{payload.ml_model_prediction.model_version || '1.0.0-mimic-demo'}
                                </span>
                              </div>

                              <span className={`px-2 py-0.5 rounded font-mono text-[10px] font-bold border flex items-center gap-1 ${
                                payload.ml_model_prediction.status === 'SUCCESS'
                                  ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                                  : 'bg-amber-100 text-amber-800 border-amber-300'
                              }`}>
                                {payload.ml_model_prediction.status === 'SUCCESS' ? (
                                  <><CheckCircle2 className="w-3 h-3 text-emerald-700" /> ML PREDICTION: SUCCESS</>
                                ) : (
                                  <><AlertCircle className="w-3 h-3 text-amber-700" /> ML SERVICE: {payload.ml_model_prediction.status}</>
                                )}
                              </span>
                            </div>

                            {payload.ml_model_prediction.status === 'SUCCESS' ? (
                              <div className="space-y-3">
                                {/* Predicted Acuity Banner */}
                                <div className="p-3 bg-white/90 rounded-lg border border-slate-200 shadow-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                                  <div>
                                    <p className="text-[11px] text-slate-500 font-medium">Model Predicted Acuity Category</p>
                                    <p className="text-sm font-extrabold text-slate-900 mt-0.5 flex items-center gap-2">
                                      <span className={`w-2.5 h-2.5 rounded-full ${payload.ml_model_prediction.predicted_class === 1 ? 'bg-red-500 animate-pulse' : 'bg-sky-500'}`} />
                                      {payload.ml_model_prediction.class_label}
                                    </p>
                                    <p className="text-[10px] text-slate-500 mt-1 italic">
                                      Binary category prediction: Class 1 (ESI 1–2 High Acuity) vs Class 0 (ESI 3–4 Standard/Lower Acuity). Model does not predict exact 5-level ESI.
                                    </p>
                                  </div>

                                  <div className="text-right shrink-0">
                                    <p className="text-[10px] font-mono text-slate-400">Features Evaluated</p>
                                    <p className="text-xs font-mono font-bold text-slate-700">30 Verified Triage Features</p>
                                    {payload.ml_model_prediction.derived_shock_index && (
                                      <p className="text-[10px] font-mono text-slate-500">Shock Index: {payload.ml_model_prediction.derived_shock_index}</p>
                                    )}
                                  </div>
                                </div>

                                {/* Probabilities Bar */}
                                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                                  <div className="p-2.5 bg-white/80 rounded-lg border border-slate-200 space-y-1.5">
                                    <div className="flex justify-between items-center text-[11px]">
                                      <span className="font-semibold text-slate-700">High-Acuity Probability (ESI 1–2)</span>
                                      <span className="font-mono font-bold text-red-600">
                                        {(payload.ml_model_prediction.high_acuity_probability * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                    <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                                      <div
                                        className="bg-red-500 h-2 rounded-full transition-all duration-500"
                                        style={{ width: `${Math.round(payload.ml_model_prediction.high_acuity_probability * 100)}%` }}
                                      />
                                    </div>
                                  </div>

                                  <div className="p-2.5 bg-white/80 rounded-lg border border-slate-200 space-y-1.5">
                                    <div className="flex justify-between items-center text-[11px]">
                                      <span className="font-semibold text-slate-700">Standard-Acuity Probability (ESI 3–4)</span>
                                      <span className="font-mono font-bold text-sky-600">
                                        {(payload.ml_model_prediction.standard_acuity_probability * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                    <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                                      <div
                                        className="bg-sky-500 h-2 rounded-full transition-all duration-500"
                                        style={{ width: `${Math.round(payload.ml_model_prediction.standard_acuity_probability * 100)}%` }}
                                      />
                                    </div>
                                  </div>
                                </div>

                                {/* Research Warning */}
                                <div className="p-2.5 bg-amber-500/10 border border-amber-300/60 rounded-lg text-[11px] text-amber-900 flex items-start gap-2">
                                  <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
                                  <p>
                                    <strong>RESEARCH PROTOTYPE ONLY:</strong> This ML prediction is non-prescriptive research decision support. Clinical safety gating rules and human clinician sign-off are required. Never use for autonomous triage or care routing.
                                  </p>
                                </div>
                              </div>
                            ) : (
                              <div className="p-3 bg-white/90 rounded-lg border border-amber-200 space-y-1.5 text-[11px]">
                                <p className="font-bold text-amber-800 flex items-center gap-1.5">
                                  <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                                  ML Service Communication Status: {payload.ml_model_prediction.status}
                                </p>
                                <p className="text-slate-600">
                                  {payload.ml_model_prediction.error || 'The standalone ML prediction service (port 8001) could not be reached.'}
                                </p>
                                <p className="text-slate-500 text-[10px] italic">
                                  MediAgent safely defaulted to deterministic clinical guideline rules. Start the ML service using <code className="bg-slate-100 px-1 py-0.5 rounded text-slate-800">run_ml_service.bat</code> to enable live XGBoost inference.
                                </p>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Agent C Output */}
                    {payload.triggered_rules && (
                      <div className="p-3 bg-amber-50 rounded-lg border border-amber-200 space-y-2 text-amber-700">
                        <p className="font-semibold text-xs flex items-center gap-1.5">
                          <ShieldAlert className="w-3.5 h-3.5 text-amber-600" />
                          Deterministic Safety Rules Check (Passed: {payload.safety_gate_passed ? 'YES' : 'OVERRIDE ENFORCED'})
                        </p>
                        {payload.triggered_rules.map((r: any, idx: number) => (
                          <div key={idx} className="p-2 bg-white rounded-lg border border-slate-200 text-[11px]">
                            <span className="font-mono font-bold text-amber-600">{r.rule_id}: {r.rule_name}</span>
                            <p className="text-slate-600 mt-0.5">{r.reason}</p>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Agent D Output */}
                    {payload.evidence_items && (
                      <div className="p-3 bg-slate-50 rounded-lg border border-slate-100 space-y-2">
                        <p className="font-semibold text-xs text-slate-900 flex items-center gap-1.5">
                          <BookOpen className="w-3.5 h-3.5 text-slate-400" />
                          Retrieved Medical Passages ({payload.evidence_count} results)
                        </p>
                        <div className="space-y-1.5">
                          {payload.evidence_items.map((ev: any, idx: number) => (
                            <div key={idx} className="p-2 bg-white rounded-lg border border-slate-200 text-[11px]">
                              <p className="font-semibold text-slate-900">{ev.document_title} <span className="font-mono text-slate-400">({ev.source_identifier})</span></p>
                              <p className="text-slate-500 line-clamp-2 mt-0.5">{ev.snippet}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Agent E Output */}
                    {payload.audited_claims && (
                      <div className="p-3 bg-emerald-50 rounded-lg border border-emerald-200 space-y-2">
                        <div className="flex items-center justify-between">
                          <p className="font-semibold text-xs text-emerald-700">Critic Claim Verification Status: {payload.verification_status}</p>
                          <span className="font-mono text-xs text-emerald-700 font-semibold">Support Ratio: {Math.round(payload.supported_claims_ratio * 100)}%</span>
                        </div>
                        {payload.audited_claims.map((c: any, idx: number) => (
                          <div key={idx} className="p-2 bg-white rounded-lg border border-slate-200 flex items-start justify-between text-xs">
                            <div>
                              <p className="font-medium text-slate-900 text-[11px]">{c.claim}</p>
                              <p className="text-slate-400 text-[10px]">Source: {c.source_title}</p>
                            </div>
                            <span className="px-1.5 py-0.2 rounded bg-emerald-50 text-emerald-600 border border-emerald-200 font-mono text-[10px] shrink-0">
                              {c.support_status}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Agent F Output */}
                    {payload.title && (
                      <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-lg space-y-2">
                        <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                          <span className="font-semibold text-xs text-slate-900">{payload.title}</span>
                          <span className="text-[10px] px-2 py-0.2 rounded bg-emerald-50 text-emerald-600 font-mono border border-emerald-200">
                            Draft Report Ready
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-500">{payload.summary}</p>
                        <div className="pt-1">
                          <button
                            onClick={() => onNavigate('reports', activeCaseId)}
                            className="gh-btn-primary text-xs flex items-center gap-1.5"
                          >
                            <FileText className="w-3.5 h-3.5" /> View Clinical Report
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
