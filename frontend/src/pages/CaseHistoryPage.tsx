import React, { useEffect, useState } from 'react';
import { History, Search, Trash2, ArrowRight, AlertTriangle, RefreshCw, ChevronLeft, ChevronRight } from 'lucide-react';
import { api } from '../services/api';
import type { CaseData } from '../types';

interface CaseHistoryPageProps {
  onNavigate: (tab: string, caseId?: string) => void;
}

export const CaseHistoryPage: React.FC<CaseHistoryPageProps> = ({ onNavigate }) => {
  const [cases, setCases] = useState<CaseData[]>([]);
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [esiFilter, setEsiFilter] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Pagination
  const [page, setPage] = useState(1);
  const pageSize = 10;

  // Deletion modal
  const [caseToDelete, setCaseToDelete] = useState<CaseData | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    loadCases();
  }, [searchTerm, statusFilter, esiFilter]);

  const loadCases = async () => {
    try {
      setLoading(true);
      setError(null);
      const params: any = {};
      if (searchTerm.trim()) params.q = searchTerm.trim();
      if (statusFilter) params.status = statusFilter;
      if (esiFilter) params.esi_level = parseInt(esiFilter, 10);
      const list = await api.getCases(params);
      setCases(list);
      setPage(1);
    } catch (err: any) {
      setError(err.message || 'Failed to load case history');
    } finally {
      setLoading(false);
    }
  };

  const handleDeleteConfirm = async () => {
    if (!caseToDelete) return;
    try {
      setDeleting(true);
      await api.deleteCase(caseToDelete.id);
      setCaseToDelete(null);
      await loadCases();
    } catch (err: any) {
      setError(err.message || 'Failed to delete case record');
    } finally {
      setDeleting(false);
    }
  };

  const getEsiBadge = (esi?: number) => {
    if (!esi) return <span className="text-slate-400 font-mono text-[11px]">Pending</span>;
    const colors: Record<number, string> = {
      1: 'bg-red-50 text-red-600 border-red-200',
      2: 'bg-amber-50 text-amber-600 border-amber-200',
      3: 'bg-yellow-50 text-yellow-600 border-yellow-200',
      4: 'bg-sky-50 text-sky-600 border-sky-200',
      5: 'bg-emerald-50 text-emerald-600 border-emerald-200',
    };
    return (
      <span className={`px-2 py-0.5 rounded border text-[11px] font-mono font-semibold ${colors[esi] || 'bg-slate-100 text-slate-700'}`}>
        ESI {esi}
      </span>
    );
  };

  const totalPages = Math.max(1, Math.ceil(cases.length / pageSize));
  const paginatedCases = cases.slice((page - 1) * pageSize, page * pageSize);

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <History className="w-5 h-5 text-slate-400" />
            Case History & Database Records
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Complete database audit registry of all intake cases, ESI assignments, and review statuses.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={loadCases}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
            title="Refresh case table"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="gh-card p-3.5 flex flex-col sm:flex-row items-center gap-3">
        <div className="relative flex-1 w-full">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Search by case number, complaint, or symptoms..."
            className="gh-input pl-9 text-xs"
          />
        </div>

        <div className="flex items-center gap-2 w-full sm:w-auto">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="gh-input text-xs"
          >
            <option value="">All Statuses</option>
            <option value="INTAKE_COMPLETED">Intake Completed</option>
            <option value="AWAITING_REVIEW">Awaiting Review</option>
            <option value="APPROVED">Approved</option>
          </select>

          <select
            value={esiFilter}
            onChange={(e) => setEsiFilter(e.target.value)}
            className="gh-input text-xs font-mono"
          >
            <option value="">All ESI Levels</option>
            <option value="1">ESI Level 1</option>
            <option value="2">ESI Level 2</option>
            <option value="3">ESI Level 3</option>
            <option value="4">ESI Level 4</option>
            <option value="5">ESI Level 5</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {/* Cases Table */}
      <div className="gh-card overflow-hidden">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-medium text-[11px]">
              <th className="py-3 px-4 font-mono">Case Number</th>
              <th className="py-3 px-4">Demographics</th>
              <th className="py-3 px-4">Chief Complaint</th>
              <th className="py-3 px-4">Acuity</th>
              <th className="py-3 px-4">Status</th>
              <th className="py-3 px-4 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {loading ? (
              <tr>
                <td colSpan={6} className="py-8 text-center text-slate-400 text-xs">
                  Loading case registry...
                </td>
              </tr>
            ) : paginatedCases.length === 0 ? (
              <tr>
                <td colSpan={6} className="py-8 text-center text-slate-400 text-xs">
                  No cases found matching your search or filters.
                </td>
              </tr>
            ) : (
              paginatedCases.map((c) => (
                <tr key={c.id} className="hover:bg-slate-50/80 transition-colors">
                  <td className="py-3 px-4 font-mono font-semibold text-slate-900">{c.case_number}</td>
                  <td className="py-3 px-4 text-slate-500">{c.patient_age}yo {c.patient_gender}</td>
                  <td className="py-3 px-4 font-medium text-slate-700 max-w-xs truncate">{c.chief_complaint}</td>
                  <td className="py-3 px-4">{getEsiBadge(c.esi_level)}</td>
                  <td className="py-3 px-4">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                        c.status === 'APPROVED'
                          ? 'bg-emerald-50 text-emerald-700 border-emerald-200 font-semibold'
                          : c.status === 'AWAITING_REVIEW'
                          ? 'bg-amber-50 text-amber-700 border-amber-200 font-semibold'
                          : 'bg-slate-100 text-slate-700 border-slate-200'
                      }`}
                    >
                      {c.status}
                    </span>
                  </td>
                  <td className="py-3 px-4 text-right">
                    <div className="flex items-center justify-end gap-1.5">
                      <button
                        onClick={() => onNavigate('assessment', c.id)}
                        className="gh-btn-secondary text-[11px] px-2 py-0.5 font-medium flex items-center gap-1"
                      >
                        <span>Open</span>
                        <ArrowRight className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => setCaseToDelete(c)}
                        title="Delete case record"
                        className="p-1.5 rounded-lg hover:bg-red-50 text-slate-400 hover:text-red-600 transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>

        {/* Pagination Bar */}
        {cases.length > pageSize && (
          <div className="px-4 py-3 bg-slate-50 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span>
              Showing {(page - 1) * pageSize + 1} to {Math.min(page * pageSize, cases.length)} of {cases.length} cases
            </span>
            <div className="flex items-center gap-1.5">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="p-1 rounded gh-btn-secondary disabled:opacity-40"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="font-mono text-[11px] px-2 text-slate-900 font-semibold">
                {page} / {totalPages}
              </span>
              <button
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="p-1 rounded gh-btn-secondary disabled:opacity-40"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Delete Confirmation Modal */}
      {caseToDelete && (
        <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-xl max-w-md w-full p-5 space-y-4 shadow-xl border border-red-200">
            <div className="flex items-center gap-2.5 text-red-600">
              <AlertTriangle className="w-5 h-5 shrink-0" />
              <h3 className="text-sm font-bold text-slate-900">Confirm Case Deletion</h3>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">
              Are you sure you want to permanently delete case{' '}
              <strong className="text-slate-900 font-mono">{caseToDelete.case_number}</strong> ({caseToDelete.chief_complaint})? This action will remove all associated agent execution traces and draft clinical reports.
            </p>

            <div className="flex items-center justify-end gap-2 pt-2 border-t border-slate-100">
              <button
                type="button"
                onClick={() => setCaseToDelete(null)}
                className="gh-btn-secondary text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeleteConfirm}
                disabled={deleting}
                className="gh-btn-danger text-xs font-semibold"
              >
                {deleting ? 'Deleting...' : 'Delete Permanently'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
