import React, { useEffect, useState } from 'react';
import { FileText, Download, ShieldAlert, ArrowRight, Printer, RefreshCw, CheckCircle2, History } from 'lucide-react';
import { api } from '../services/api';
import type { ClinicalReport, CaseData } from '../types';

interface ReportsPageProps {
  selectedCaseId?: string;
  onNavigate: (tab: string, caseId?: string) => void;
}

export const ReportsPage: React.FC<ReportsPageProps> = ({ selectedCaseId, onNavigate }) => {
  const [cases, setCases] = useState<CaseData[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string>(selectedCaseId || '');
  const [activeReport, setActiveReport] = useState<ClinicalReport | null>(null);
  const [reportHistory, setReportHistory] = useState<ClinicalReport[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [exportLoading, setExportLoading] = useState<boolean>(false);
  const [generating, setGenerating] = useState<boolean>(false);
  const [activeSection, setActiveSection] = useState<string>('all');

  useEffect(() => {
    loadCases();
  }, []);

  useEffect(() => {
    if (selectedCaseId) {
      setActiveCaseId(selectedCaseId);
      loadReports(selectedCaseId);
    }
  }, [selectedCaseId]);

  const loadCases = async () => {
    try {
      const list = await api.getCases();
      setCases(list);
      if (!activeCaseId && list.length > 0) {
        setActiveCaseId(list[0].id);
        loadReports(list[0].id);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load cases');
    }
  };

  const loadReports = async (cId: string) => {
    try {
      setError(null);
      const list = await api.getCaseReports(cId);
      setReportHistory(list);
      if (list.length > 0) {
        setActiveReport(list[0]);
      } else {
        setActiveReport(null);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load reports');
    }
  };

  const handleGenerateReport = async () => {
    if (!activeCaseId) return;
    try {
      setGenerating(true);
      setError(null);
      setSuccessMsg(null);
      const rep = await api.generateCaseReport(activeCaseId);
      setActiveReport(rep);
      setSuccessMsg(`Generated Version ${rep.version} structured clinical research report!`);
      await loadReports(activeCaseId);
    } catch (err: any) {
      setError(err.message || 'Failed to generate report');
    } finally {
      setGenerating(false);
    }
  };

  const handleExportPdf = async () => {
    if (!activeCaseId) return;
    try {
      setExportLoading(true);
      setError(null);
      const res = await api.exportCaseReportPdf(activeCaseId);
      window.open(api.getReportDownloadUrl(res.id), '_blank');
      setSuccessMsg(`Exported PDF: ${res.filename} (${Math.round(res.file_size / 1024)} KB)`);
    } catch (err: any) {
      setError(err.message || 'Failed to export PDF');
    } finally {
      setExportLoading(false);
    }
  };

  const handleExportDocx = async () => {
    if (!activeCaseId) return;
    try {
      setExportLoading(true);
      setError(null);
      const res = await api.exportCaseReportDocx(activeCaseId);
      if (res.status === 'SUCCESS') {
        window.open(api.getReportDownloadUrl(res.report_id), '_blank');
        setSuccessMsg(`Exported DOCX: ${res.filename}`);
      } else {
        setError(res.message || 'DOCX export is not available in current environment; use PDF export.');
      }
    } catch (err: any) {
      setError(err.message || 'Failed to export DOCX');
    } finally {
      setExportLoading(false);
    }
  };

  const handlePrint = () => {
    window.print();
  };

  const sec = activeReport?.structured_sections || {};
  const secA = sec.section_a_case_information || {};
  const secB = sec.section_b_clinical_summary || {};
  const secC = sec.section_c_ml_assessment || {};
  const secD = sec.section_d_medical_evidence || {};
  const secE = sec.section_e_safety_assessment || {};
  const secF = sec.section_f_critic_review || {};
  const secG = sec.section_g_multi_agent_consensus || {};
  const secH = sec.section_h_human_review || {};
  const secI = sec.section_i_limitations_and_disclaimers || {};

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <FileText className="w-5 h-5 text-slate-400" />
            Clinical Research Reports (Agent F)
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Structured 9-section evidence-grounded reports integrating ML probabilities, guidelines, safety rules, and clinician sign-off.
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <select
            value={activeCaseId}
            onChange={(e) => {
              setActiveCaseId(e.target.value);
              loadReports(e.target.value);
            }}
            className="gh-input max-w-xs text-xs font-mono"
          >
            {cases.map((c) => (
              <option key={c.id} value={c.id}>
                {c.case_number} — {c.chief_complaint.substring(0, 30)}...
              </option>
            ))}
          </select>

          <button
            onClick={handleGenerateReport}
            disabled={generating}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${generating ? 'animate-spin' : ''}`} />
            {generating ? 'Synthesizing...' : 'Regenerate Report'}
          </button>

          {activeReport && (
            <div className="flex items-center gap-2">
              <button
                onClick={handleExportPdf}
                disabled={exportLoading}
                className="gh-btn-primary text-xs flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" /> PDF Report
              </button>
              <button
                onClick={handleExportDocx}
                disabled={exportLoading}
                className="gh-btn-secondary text-xs flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" /> DOCX
              </button>
              <button
                onClick={handlePrint}
                className="gh-btn-secondary text-xs flex items-center gap-1.5"
              >
                <Printer className="w-3.5 h-3.5" /> Print
              </button>
            </div>
          )}
        </div>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {successMsg && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-emerald-700 text-xs flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>{successMsg}</span>
        </div>
      )}

      {/* Main Report View */}
      {!activeReport ? (
        <div className="gh-card p-12 text-center text-slate-500 space-y-3">
          <FileText className="w-8 h-8 text-slate-400 mx-auto opacity-40" />
          <p className="font-semibold text-xs text-slate-900">No report draft generated for this case yet.</p>
          <div className="flex items-center justify-center gap-2">
            <button onClick={handleGenerateReport} className="gh-btn-primary text-xs">
              Generate Structured Report Now
            </button>
            <button onClick={() => onNavigate('assessment', activeCaseId)} className="gh-btn-secondary text-xs">
              Run Multi-Agent Assessment
            </button>
          </div>
        </div>
      ) : (
        <div id="printable-report" className="gh-card p-6 space-y-6">
          {/* Advisory Notice */}
          <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg flex items-center justify-between text-sky-900 text-xs">
            <div className="flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-sky-600 shrink-0" />
              <span>{activeReport.disclaimer}</span>
            </div>
            <span className="font-mono text-[10px] bg-white text-slate-700 border border-sky-200 px-2 py-0.5 rounded font-semibold shadow-xs">
              REPORT VERSION {activeReport.version}
            </span>
          </div>

          {/* Report Header */}
          <div className="flex items-start justify-between border-b border-slate-100 pb-4 flex-wrap gap-2">
            <div>
              <h2 className="text-lg font-bold text-slate-900">{activeReport.title}</h2>
              <p className="text-xs text-slate-500 mt-0.5">Synthesized by MediAgent Clinical Report Engine (Agent F)</p>
            </div>

            <div className="flex flex-col items-end gap-1">
              <span className={`px-2.5 py-0.5 rounded text-[11px] font-mono font-semibold border ${
                activeReport.review_status === 'REVIEWED'
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                  : activeReport.review_status === 'REQUIRES_HUMAN_REVIEW'
                  ? 'bg-amber-50 text-amber-700 border-amber-200'
                  : 'bg-slate-100 text-slate-700 border-slate-200'
              }`}>
                Review Status: {activeReport.review_status}
              </span>
              <span className="text-[11px] text-slate-500 font-mono">
                Verification: <strong className="text-slate-900">{activeReport.verification_status}</strong>
              </span>
            </div>
          </div>

          {/* Section Navigation Pills */}
          <div className="flex items-center gap-1.5 flex-wrap border-b border-slate-100 pb-3 text-xs">
            {[
              { id: 'all', label: 'All 9 Sections' },
              { id: 'sec-a', label: 'A. Case Info' },
              { id: 'sec-b', label: 'B. Clinical Summary' },
              { id: 'sec-c', label: 'C. ML Assessment' },
              { id: 'sec-d', label: 'D. Medical Evidence' },
              { id: 'sec-e', label: 'E. Safety Gates' },
              { id: 'sec-f', label: 'F. Critic Audit' },
              { id: 'sec-g', label: 'G. Consensus' },
              { id: 'sec-h', label: 'H. Human Review' },
              { id: 'sec-i', label: 'I. Limitations' },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveSection(tab.id)}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-all ${
                  activeSection === tab.id
                    ? 'bg-slate-900 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* SECTION A: Case Information */}
          {(activeSection === 'all' || activeSection === 'sec-a') && (
            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-2 text-xs">
              <h3 className="font-bold text-slate-900 tracking-wide uppercase text-[11px]">Section A: Case Information</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-[11px]">
                <div><span className="text-slate-500">Case Reference:</span> <p className="font-mono font-bold text-slate-900">{secA.case_reference || activeCaseId}</p></div>
                <div><span className="text-slate-500">Generated:</span> <p className="text-slate-700">{secA.report_generation_date || activeReport.created_at}</p></div>
                <div><span className="text-slate-500">Demographics:</span> <p className="text-slate-700">{secA.patient_age || 'N/A'}yo {secA.patient_gender || 'N/A'}</p></div>
                <div><span className="text-slate-500">Completeness:</span> <p className="font-semibold text-slate-900">{secA.information_completeness || 'COMPLETE'}</p></div>
              </div>
            </div>
          )}

          {/* SECTION B: Clinical Summary */}
          {(activeSection === 'all' || activeSection === 'sec-b') && (
            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-2 text-xs">
              <h3 className="font-bold text-slate-900 tracking-wide uppercase text-[11px]">Section B: Clinical Summary</h3>
              <div className="space-y-1.5 text-[11px]">
                <p><strong>Chief Complaint:</strong> <span className="text-slate-800">{secB.chief_complaint || activeReport.title}</span></p>
                <p><strong>Reported Symptoms:</strong> <span className="text-slate-700">{secB.patient_reported_symptoms || activeReport.patient_reported_symptoms}</span></p>
                <p><strong>Available Vital Signs:</strong> <span className="font-mono text-slate-800 font-semibold">{secB.available_vital_signs || activeReport.vitals_summary}</span></p>
                <p><strong>Missing Information:</strong> <span className="text-slate-600">{Array.isArray(secB.missing_or_uncertain_information) && secB.missing_or_uncertain_information.length > 0 ? secB.missing_or_uncertain_information.join(', ') : 'None documented'}</span></p>
              </div>
            </div>
          )}

          {/* SECTION C: ML Model Assessment */}
          {(activeSection === 'all' || activeSection === 'sec-c') && (
            <div className="p-4 bg-emerald-50/50 rounded-lg border border-emerald-200 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-bold text-emerald-900 tracking-wide uppercase text-[11px]">Section C: Machine Learning Assessment (XGBoost)</h3>
                <span className="px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 font-mono text-[10px] font-bold">
                  {secC.model_name || 'XGBoost'} {secC.model_version || 'v1.0.0'}
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[11px]">
                <div className="p-2.5 bg-white rounded border border-emerald-100">
                  <span className="text-slate-500">Predicted Category:</span>
                  <p className="font-bold text-slate-900 mt-0.5">{secC.predicted_acuity_category || 'High Acuity (ESI 1-2)'}</p>
                </div>
                <div className="p-2.5 bg-white rounded border border-emerald-100">
                  <span className="text-slate-500">High-Acuity Probability:</span>
                  <p className="font-mono font-bold text-emerald-700 mt-0.5">
                    {secC.high_acuity_probability ? `${Math.round(secC.high_acuity_probability * 100)}%` : 'Advisory'}
                  </p>
                </div>
                <div className="p-2.5 bg-white rounded border border-emerald-100">
                  <span className="text-slate-500">Standard-Acuity Probability:</span>
                  <p className="font-mono font-bold text-slate-700 mt-0.5">
                    {secC.standard_acuity_probability ? `${Math.round(secC.standard_acuity_probability * 100)}%` : 'Advisory'}
                  </p>
                </div>
              </div>
              <p className="text-[10px] text-slate-500 italic mt-1">{secC.research_limitations || 'Advisory research model.'}</p>
            </div>
          )}

          {/* SECTION D: Medical Evidence */}
          {(activeSection === 'all' || activeSection === 'sec-d') && (
            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-2 text-xs">
              <h3 className="font-bold text-slate-900 tracking-wide uppercase text-[11px]">Section D: Medical Evidence & Traceable Citations</h3>
              <div className="space-y-2">
                {Array.isArray(secD.retrieved_guidelines) && secD.retrieved_guidelines.length > 0 ? (
                  secD.retrieved_guidelines.map((g: any, idx: number) => (
                    <div key={idx} className="p-2.5 bg-white rounded border border-slate-200 space-y-1 text-[11px]">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-slate-900">[{g.source_identifier}] {g.document_title}</span>
                        <span className="font-mono text-[10px] text-sky-700 font-bold">{Math.round(g.relevance_percent || 0)}% Match</span>
                      </div>
                      <p className="text-slate-500 text-[10px]">Publisher: {g.publisher} {g.source_url && `| URL: ${g.source_url}`}</p>
                      <p className="text-slate-700 italic font-mono text-[10px]">"{g.passage_snippet}"</p>
                    </div>
                  ))
                ) : (
                  <p className="text-slate-500 italic text-[11px]">No guidelines retrieved for this presentation.</p>
                )}
              </div>
            </div>
          )}

          {/* SECTION E: Safety Assessment */}
          {(activeSection === 'all' || activeSection === 'sec-e') && (
            <div className="p-4 bg-amber-50/50 rounded-lg border border-amber-200 space-y-2 text-xs">
              <h3 className="font-bold text-amber-900 tracking-wide uppercase text-[11px]">Section E: Safety Assessment & Guardrails</h3>
              <div className="space-y-1.5 text-[11px]">
                <p><strong>Deterministic Safe ESI:</strong> <span className="font-bold text-amber-800">ESI Level {secE.final_safe_esi || activeReport.esi_level}</span></p>
                <p><strong>Under-Triage Detected:</strong> <span className="font-semibold">{secE.under_triage_detected ? 'YES — Overridden to safety floor' : 'NO'}</span></p>
                <p><strong>Triggered Red-Flag Rules:</strong> {Array.isArray(secE.triggered_rules) && secE.triggered_rules.length > 0 ? secE.triggered_rules.map((r: any) => r.rule_name).join(', ') : 'None'}</p>
                <p><strong>Safety Reason:</strong> <span className="text-slate-700">{secE.escalation_reason || 'Standard vital bounds'}</span></p>
              </div>
            </div>
          )}

          {/* SECTION F: Critic Review */}
          {(activeSection === 'all' || activeSection === 'sec-f') && (
            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-bold text-slate-900 tracking-wide uppercase text-[11px]">Section F: Critic Review & Adversarial Audit</h3>
                <span className="px-2 py-0.5 rounded font-mono text-[10px] font-bold bg-slate-200 text-slate-800">
                  {secF.critic_verdict || activeReport.verification_status}
                </span>
              </div>
              <div className="space-y-1 text-[11px] text-slate-700">
                <p><strong>Audit Explanation:</strong> {secF.critic_explanation || 'Audit complete.'}</p>
                <p><strong>Contradictions Detected:</strong> {Array.isArray(secF.identified_contradictions) && secF.identified_contradictions.length > 0 ? secF.identified_contradictions.join('; ') : 'None'}</p>
                <p><strong>Supported Claims Ratio:</strong> {secF.supported_claims_ratio ? `${Math.round(secF.supported_claims_ratio * 100)}%` : '100%'}</p>
              </div>
            </div>
          )}

          {/* SECTION G: Multi-Agent Consensus */}
          {(activeSection === 'all' || activeSection === 'sec-g') && (
            <div className="p-4 bg-sky-50/50 rounded-lg border border-sky-200 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="font-bold text-sky-900 tracking-wide uppercase text-[11px]">Section G: Multi-Agent Consensus</h3>
                <span className="px-2 py-0.5 rounded font-mono text-[10px] font-bold bg-sky-100 text-sky-800">
                  {secG.consensus_status || 'UNANIMOUS'}
                </span>
              </div>
              <div className="space-y-1 text-[11px] text-slate-700">
                <p><strong>Recommended ESI:</strong> <span className="font-bold text-slate-900">ESI Level {secG.final_recommended_esi || activeReport.esi_level}</span></p>
                <p><strong>Requires Human Review:</strong> <span className="font-semibold">{secG.requires_human_review ? 'YES (Escalated)' : 'NO'}</span></p>
                <p><strong>Consensus Explanation:</strong> {secG.consensus_explanation || 'Full agreement.'}</p>
              </div>
            </div>
          )}

          {/* SECTION H: Human-in-the-Loop Review */}
          {(activeSection === 'all' || activeSection === 'sec-h') && (
            <div className="p-4 bg-blue-50/50 rounded-lg border border-blue-200 space-y-2 text-xs">
              <h3 className="font-bold text-blue-900 tracking-wide uppercase text-[11px]">Section H: Clinician Human-in-the-Loop Review</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px]">
                <div><span className="text-slate-500">Status:</span> <p className="font-bold text-slate-900">{secH.review_status || activeReport.review_status}</p></div>
                <div><span className="text-slate-500">Clinician Sign-off:</span> <p className="font-semibold text-slate-800">{secH.is_clinician_approved ? 'YES (Verified)' : 'PENDING'}</p></div>
                <div><span className="text-slate-500">Reviewer:</span> <p className="text-slate-700">{secH.reviewer_name || 'Pending Review'}</p></div>
                <div><span className="text-slate-500">Reviewed At:</span> <p className="text-slate-700">{secH.reviewed_at || 'Not yet signed'}</p></div>
              </div>
              {secH.clinical_notes && (
                <div className="mt-2 p-2 bg-white rounded border border-blue-100 text-[11px]">
                  <span className="text-slate-500 font-medium">Clinician Notes:</span>
                  <p className="text-slate-800 mt-0.5">{secH.clinical_notes}</p>
                </div>
              )}
            </div>
          )}

          {/* SECTION I: Limitations & Disclaimers */}
          {(activeSection === 'all' || activeSection === 'sec-i') && (
            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-1.5 text-xs">
              <h3 className="font-bold text-slate-900 tracking-wide uppercase text-[11px]">Section I: Limitations, Uncertainty & Governance</h3>
              <p className="text-[11px] text-slate-600 leading-relaxed">{secI.model_limitations || 'Research prototype advisory.'}</p>
              <p className="text-[10px] text-slate-500 italic mt-1">{secI.legal_clinical_disclaimer || activeReport.disclaimer}</p>
            </div>
          )}

          {/* Footer Navigation */}
          <div className="border-t border-slate-100 pt-4 flex items-center justify-between">
            <div className="flex items-center gap-2 text-[10px] text-slate-400 font-mono">
              <History className="w-3.5 h-3.5" />
              <span>Version History: {reportHistory.length} revisions on record</span>
            </div>
            <button
              onClick={() => onNavigate('review', activeCaseId)}
              className="gh-btn-primary text-xs flex items-center gap-1.5"
            >
              <span>Go to Clinician Sign-off Queue</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
