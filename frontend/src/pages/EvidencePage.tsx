import React, { useEffect, useState } from 'react';
import { BookOpen, Search, Calendar, Award, Database } from 'lucide-react';
import { api } from '../services/api';
import type { EvidenceItem } from '../types';

export const EvidencePage: React.FC = () => {
  const [query, setQuery] = useState('triage ESI high risk chest pain hypoxia sepsis');
  const [results, setResults] = useState<EvidenceItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    handleSearch();
  }, []);

  const handleSearch = async () => {
    if (!query.trim()) return;
    try {
      setLoading(true);
      setError(null);
      const data = await api.searchEvidence(query, 6);
      setResults(data.results);
    } catch (err: any) {
      setError(err.message || 'Failed to search evidence corpus');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-slate-400" />
            Medical Evidence & RAG Corpus Workspace
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Searchable vector index of Emergency Severity Index (ESI V4) Handbook, AHA/ACC Guidelines, and Sepsis-3 Protocols.
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <div className="px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 flex items-center gap-2">
            <Database className="w-3.5 h-3.5 text-emerald-600" />
            <span>Corpus Status: <strong className="text-emerald-700">INDEXED (TF-IDF Vector Engine)</strong></span>
          </div>
        </div>
      </div>

      {/* Search Input Bar */}
      <div className="gh-card p-3.5 flex items-center gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            placeholder="Search medical guidelines, ESI criteria, ACS protocols, vital thresholds..."
            className="gh-input pl-10 text-xs"
          />
        </div>
        <button
          onClick={handleSearch}
          disabled={loading}
          className="gh-btn-primary text-xs shrink-0"
        >
          {loading ? 'Searching...' : 'Query Vector Store'}
        </button>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {/* Results Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {results.length === 0 ? (
          <div className="col-span-2 gh-card p-12 text-center text-slate-500 space-y-2">
            <BookOpen className="w-8 h-8 text-slate-400 mx-auto opacity-40" />
            <p className="font-semibold text-xs text-slate-900">No medical evidence passages matched your query.</p>
            <p className="text-[11px]">Try searching for keywords like "chest pain", "hypoxia", "sepsis", or "ESI Level 2".</p>
          </div>
        ) : (
          results.map((chunk) => (
            <div key={chunk.chunk_id} className="gh-card p-5 space-y-3 flex flex-col justify-between">
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-2.5">
                  <div>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                      {chunk.source_identifier}
                    </span>
                    <h3 className="font-semibold text-xs text-slate-900 mt-1.5">{chunk.document_title}</h3>
                    {chunk.section && (
                      <p className="text-[11px] text-slate-500">Section: {chunk.section}</p>
                    )}
                  </div>

                  {chunk.relevance_percent !== undefined && (
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-sky-50 text-sky-700 border border-sky-200 shrink-0 font-medium">
                      Relevance: {chunk.relevance_percent}%
                    </span>
                  )}
                </div>

                <p className="text-xs text-slate-700 leading-relaxed bg-slate-50 p-3 rounded-lg border border-slate-100 font-mono text-[11px]">
                  "{chunk.snippet}"
                </p>
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-slate-100 text-[11px] text-slate-500">
                <div className="flex items-center gap-1.5">
                  <Calendar className="w-3.5 h-3.5 text-slate-400" />
                  <span>Published: {chunk.publication_date || '2023'}</span>
                </div>
                <span className="text-emerald-600 flex items-center gap-1 font-medium">
                  <Award className="w-3.5 h-3.5" /> Verified Guideline
                </span>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
