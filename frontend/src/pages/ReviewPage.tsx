import React, { useEffect, useState } from 'react';
import { CheckSquare, ShieldAlert, CheckCircle2 } from 'lucide-react';
import { api } from '../services/api';
import type { CaseData, ClinicalReport } from '../types';

interface ReviewPageProps {
  selectedCaseId?: string;
  onNavigate: (tab: string, caseId?: string) => void;
}

export const ReviewPage: React.FC<ReviewPageProps> = ({ selectedCaseId }) => {
  const [cases, setCases] = useState<CaseData[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>(selectedCaseId || '');
  const [caseData, setCaseData] = useState<CaseData | null>(null);
  const [report, setReport] = useState<ClinicalReport | null>(null);
  const [consensus, setConsensus] = useState<any>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  // Review Form state - 5 Formal Statuses
  const [decision, setDecision] = useState<'REVIEWED' | 'REQUIRES_HUMAN_REVIEW' | 'OVERRIDE' | 'REJECT' | 'INSUFFICIENT_INFORMATION'>('REVIEWED');
  const [overrideEsi, setOverrideEsi] = useState<number>(2);
  const [overrideReason, setOverrideReason] = useState<string>('');
  const [reviewNotes, setReviewNotes] = useState<string>('');

  useEffect(() => {
    loadCases();
  }, []);

  useEffect(() => {
    if (selectedCaseId) {
      setActiveCaseId(selectedCaseId);
      loadCaseAndReport(selectedCaseId);
    }
  }, [selectedCaseId]);

  const loadCases = async () => {
    try {
      const list = await api.getCases();
      setCases(list);
      if (!activeCaseId && list.length > 0) {
        setActiveCaseId(list[0].id);
        loadCaseAndReport(list[0].id);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load review queue');
    }
  };

  const loadCaseAndReport = async (cId: string) => {
    try {
      setSuccessMsg(null);
      const c = await api.getCaseById(cId);
      setCaseData(c);
      const reportsList = await api.getCaseReports(cId);
      if (reportsList.length > 0) {
        setReport(reportsList[0]);
      } else {
        setReport(null);
      }
      try {
        const cons = await api.getCaseConsensus(cId);
        setConsensus(cons);
      } catch (e) {
        setConsensus(null);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load case report for review');
    }
  };

  const handleSubmitReview = async (e: React.FormEvent) => {
    e.preventDefault();

    if (decision === 'OVERRIDE' && !overrideReason.trim()) {
      setError('An override reason is required when overriding the AI triage recommendation.');
      return;
    }

    try {
      setSubmitting(true);
      setError(null);

      await api.submitCaseReview(activeCaseId, {
        status: decision,
        reviewer_name: 'Dr. Marcus Vance, MD (Emergency Medicine)',
        clinician_esi: decision === 'OVERRIDE' ? overrideEsi : undefined,
        override_reason: decision === 'OVERRIDE' ? overrideReason : undefined,
        clinical_notes: reviewNotes
      });

      setSuccessMsg(`Clinician review decision '${decision}' successfully applied and logged to audit trail!`);
      await loadCaseAndReport(activeCaseId);
      await loadCases();
    } catch (err: any) {
      setError(err.message || 'Failed to submit review');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <CheckSquare className="w-5 h-5 text-slate-400" />
            Clinician Review & Sign-Off Workspace
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Authorized physician review queue. Inspect AI triage rationale, safety rule flags, citations, and approve or override.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <label className="text-slate-500 font-medium">Select Review Case:</label>
          <select
            value={activeCaseId}
            onChange={(e) => {
              setActiveCaseId(e.target.value);
              loadCaseAndReport(e.target.value);
            }}
            className="gh-input max-w-xs text-xs font-mono"
          >
            {cases.map((c) => (
              <option key={c.id} value={c.id}>
                {c.case_number} — [{c.status}] {c.chief_complaint.substring(0, 25)}...
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {successMsg && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-emerald-700 text-xs flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600" />
          <span>{successMsg}</span>
        </div>
      )}

      {/* Main Review Split View */}
      {caseData && report ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
          {/* Left Column: Case Facts & AI Draft Report Inspection */}
          <div className="lg:col-span-2 space-y-4">
            {/* Case Demographics Card */}
            <div className="gh-card p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                <span className="font-mono text-xs font-bold text-slate-900">{caseData.case_number}</span>
                <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200 font-mono text-[10px] font-semibold">
                  {caseData.status}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <p className="text-slate-500">Chief Complaint:</p>
                  <p className="font-semibold text-slate-900 mt-0.5">{caseData.chief_complaint}</p>
                </div>
                <div>
                  <p className="text-slate-500">Patient Demographics:</p>
                  <p className="font-semibold text-slate-900 mt-0.5">{caseData.patient_age}yo {caseData.patient_gender}</p>
                </div>
                <div>
                  <p className="text-slate-500">Reported Symptoms:</p>
                  <p className="text-slate-700 mt-0.5">{caseData.symptoms}</p>
                </div>
                <div>
                  <p className="text-slate-500">Vitals Summary:</p>
                  <p className="font-mono text-slate-700 mt-0.5 text-[11px]">
                    {caseData.vitals ? `HR:${caseData.vitals.heart_rate || 'N/A'} BP:${caseData.vitals.systolic_bp || 'N/A'}/${caseData.vitals.diastolic_bp || 'N/A'} SpO2:${caseData.vitals.spo2 || 'N/A'}%` : 'No vitals'}
                  </p>
                </div>
              </div>
            </div>

            {/* Multi-Agent Consensus Status Card */}
            {consensus && (
              <div className="gh-card p-5 space-y-3 bg-slate-50 border-slate-200">
                <div className="flex items-center justify-between border-b border-slate-200 pb-2.5">
                  <h3 className="font-semibold text-xs text-slate-900 flex items-center gap-1.5">
                    Multi-Agent Consensus Arbiter
                  </h3>
                  <span className={`px-2 py-0.5 rounded font-mono text-[10px] font-bold ${
                    consensus.consensus_status === 'UNANIMOUS' ? 'bg-emerald-100 text-emerald-800' :
                    consensus.consensus_status === 'SAFETY_OVERRIDE' ? 'bg-red-100 text-red-800' :
                    consensus.consensus_status === 'CRITIC_OVERRIDE' ? 'bg-amber-100 text-amber-800' :
                    consensus.consensus_status === 'DISAGREEMENT' ? 'bg-purple-100 text-purple-800' :
                    'bg-slate-200 text-slate-700'
                  }`}>
                    {consensus.consensus_status}
                  </span>
                </div>

                <p className="text-xs text-slate-700 leading-relaxed">
                  {consensus.explanation}
                </p>

                {consensus.escalation_reasons && consensus.escalation_reasons.length > 0 && (
                  <div className="p-2.5 bg-amber-50 rounded border border-amber-200 space-y-1 text-[11px] text-amber-800">
                    <p className="font-semibold text-amber-700">Consensus Escalation Triggers:</p>
                    <ul className="list-disc pl-4 space-y-0.5">
                      {consensus.escalation_reasons.map((r: string, idx: number) => (
                        <li key={idx}>{r}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* ML Model Probability Indicator if present */}
                {consensus.ml_prediction_summary && consensus.ml_prediction_summary.status === 'SUCCESS' && (
                  <div className="p-2.5 bg-white rounded border border-slate-200 text-[11px] flex items-center justify-between">
                    <span className="font-semibold text-slate-700">ML XGBoost Probability:</span>
                    <span className="font-mono text-slate-900 font-bold">
                      High-Acuity: {Math.round(consensus.ml_prediction_summary.high_acuity_probability * 100)}% | Standard: {Math.round(consensus.ml_prediction_summary.standard_acuity_probability * 100)}%
                    </span>
                  </div>
                )}
              </div>
            )}

            {/* AI Draft Report & Rationale */}
            <div className="gh-card p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                <h3 className="font-semibold text-xs text-slate-900">AI Proposed Triage Draft</h3>
                <span className="px-2.5 py-0.5 bg-sky-50 border border-sky-200 text-sky-700 font-mono font-bold text-xs rounded">
                  {report.triage_recommendation}
                </span>
              </div>

              <div className="space-y-1.5 text-xs">
                <p className="font-medium text-slate-500">Proposed Rationale:</p>
                <p className="p-3 bg-slate-50 rounded-lg border border-slate-100 text-slate-700 whitespace-pre-line leading-relaxed text-[11px]">
                  {report.rationale}
                </p>
              </div>

              {/* Safety Rule Warnings */}
              {caseData.safety_flags && caseData.safety_flags.length > 0 && (
                <div className="p-3 bg-amber-50 rounded-lg border border-amber-200 space-y-1.5 text-xs text-amber-800">
                  <p className="font-semibold flex items-center gap-1.5 text-amber-700">
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-600" />
                    Triggered Safety Rules:
                  </p>
                  {caseData.safety_flags.map((sf, idx) => (
                    <div key={idx} className="p-2 bg-white rounded border border-amber-200 text-[11px]">
                      <span className="font-mono font-bold text-amber-700">{sf.rule_id}: {sf.rule_name}</span>
                      <p className="text-slate-600 mt-0.5">{sf.reason}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Clinician Action Panel */}
          <div className="gh-card p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900 border-b border-slate-100 pb-2.5">
              Clinician Decision Form
            </h3>

            <form onSubmit={handleSubmitReview} className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-slate-500 mb-2">Clinician Review Status Decision</label>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                  {[
                    { id: 'REVIEWED', label: 'Reviewed (Sign-off)', style: 'bg-emerald-50 text-emerald-700 border-emerald-300 ring-2 ring-emerald-500' },
                    { id: 'REQUIRES_HUMAN_REVIEW', label: 'Requires Senior Review', style: 'bg-amber-50 text-amber-700 border-amber-300 ring-2 ring-amber-500' },
                    { id: 'OVERRIDE', label: 'Override ESI Acuity', style: 'bg-sky-50 text-sky-700 border-sky-300 ring-2 ring-sky-500' },
                    { id: 'INSUFFICIENT_INFORMATION', label: 'Insufficient Info', style: 'bg-purple-50 text-purple-700 border-purple-300 ring-2 ring-purple-500' },
                    { id: 'REJECT', label: 'Reject Assessment', style: 'bg-red-50 text-red-700 border-red-300 ring-2 ring-red-500' },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setDecision(opt.id as any)}
                      className={`p-2 rounded-lg border font-semibold text-center transition-all text-[11px] ${
                        decision === opt.id
                          ? opt.style
                          : 'bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Conditional Override ESI Level */}
              {decision === 'OVERRIDE' && (
                <div className="p-3 bg-amber-50 rounded-lg border border-amber-200 space-y-3">
                  <div>
                    <label className="block text-[11px] font-semibold text-amber-800 mb-1">New Clinician ESI Level (1-5)</label>
                    <select
                      value={overrideEsi}
                      onChange={(e) => setOverrideEsi(parseInt(e.target.value, 10))}
                      className="gh-input text-xs font-mono font-bold"
                    >
                      <option value={1}>ESI Level 1 — Immediate Resuscitation</option>
                      <option value={2}>ESI Level 2 — Emergent / High Risk</option>
                      <option value={3}>ESI Level 3 — Urgent (2+ Resources)</option>
                      <option value={4}>ESI Level 4 — Less Urgent (1 Resource)</option>
                      <option value={5}>ESI Level 5 — Non-Urgent (0 Resources)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-[11px] font-semibold text-amber-800 mb-1">
                      Mandatory Override Reason <span className="text-red-500">*</span>
                    </label>
                    <textarea
                      required
                      rows={2}
                      value={overrideReason}
                      onChange={(e) => setOverrideReason(e.target.value)}
                      className="gh-input text-xs"
                      placeholder="Explain clinical rationale for overriding AI triage recommendation..."
                    />
                  </div>
                </div>
              )}

              <div>
                <label className="block text-xs font-medium text-slate-500 mb-1">Clinician Review Notes</label>
                <textarea
                  rows={3}
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  className="gh-input text-xs"
                  placeholder="Optional review observations, bedside findings, or ECG results..."
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full py-2.5 gh-btn-primary text-xs font-semibold flex items-center justify-center gap-1.5"
              >
                {submitting ? 'Recording Decision...' : 'Commit Clinician Review & Audit Event'}
                <CheckCircle2 className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>
        </div>
      ) : (
        <div className="gh-card p-12 text-center space-y-2">
          <CheckSquare className="w-8 h-8 text-slate-300 mx-auto" />
          <p className="text-sm font-semibold text-slate-900">Clinician Review Queue is Clear</p>
          <p className="text-xs text-slate-500">
            No pending cases require review or override sign-off at this time.
          </p>
        </div>
      )}
    </div>
  );
};
