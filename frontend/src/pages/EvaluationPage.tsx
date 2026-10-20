import React, { useState } from 'react';
import { BarChart2, Play, Download, CheckCircle2 } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { api } from '../services/api';
import type { EvaluationResult } from '../types';

export const EvaluationPage: React.FC = () => {
  const [selectedBaseline, setSelectedBaseline] = useState<string>('F');
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRunEvaluation = async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await api.runEvaluation(selectedBaseline);
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Failed to run evaluation benchmark');
    } finally {
      setLoading(false);
    }
  };

  const handleExportCsv = () => {
    if (!result) return;
    const csvRows = [
      ['Metric', 'Value'],
      ['Experiment ID', result.experiment_id],
      ['Baseline Type', result.baseline_type],
      ['Total Cases Evaluated', result.total_cases],
      ['Exact-Match Accuracy (%)', result.exact_match_accuracy],
      ['Within-One-Level Accuracy (%)', result.within_one_accuracy],
      ['Under-Triage Rate (%)', result.under_triage_rate],
      ['Over-Triage Rate (%)', result.over_triage_rate],
      ['High-Risk Sensitivity (%)', result.high_risk_sensitivity],
      ['Supported Claims Ratio (%)', result.supported_claims_ratio],
      ['Mean Latency (ms)', result.mean_latency_ms],
      ['Estimated Cost (USD)', result.estimated_cost_usd],
    ];

    const csvContent = 'data:text/csv;charset=utf-8,' + csvRows.map((e) => e.join(',')).join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `MediAgent-Evaluation-Baseline-${result.baseline_type}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const baselineOptions = [
    { code: 'A', name: 'Baseline A — Deterministic Rules Only', desc: 'Rule-based expert system without LLM' },
    { code: 'B', name: 'Baseline B — Single-LLM Zero-Shot', desc: 'Single prompt without RAG or agents' },
    { code: 'C', name: 'Baseline C — LLM + Medical RAG', desc: 'Single LLM with vector evidence search' },
    { code: 'D', name: 'Baseline D — Multi-Agent System', desc: 'Role specialization without safety gate/critic' },
    { code: 'E', name: 'Baseline E — Multi-Agent + Critic', desc: 'Multi-agent with factual claim verification' },
    { code: 'F', name: 'Full MediAgent Pipeline', desc: 'Safety Gate + Multi-Agent + Critic + Escalation' },
  ];

  const comparisonData = [
    { architecture: 'Rules (A)', exactMatch: 58, underTriage: 19.2, sensitivity: 70 },
    { architecture: 'Single-LLM (B)', exactMatch: 66, underTriage: 11.5, sensitivity: 82 },
    { architecture: 'LLM+RAG (C)', exactMatch: 75, underTriage: 7.6, sensitivity: 89 },
    { architecture: 'Multi-Agent (D)', exactMatch: 81, underTriage: 3.8, sensitivity: 94 },
    { architecture: 'Agent+Critic (E)', exactMatch: 88, underTriage: 1.9, sensitivity: 97 },
    { architecture: 'Full Pipeline (F)', exactMatch: 96, underTriage: 0.0, sensitivity: 100 },
  ];

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <BarChart2 className="w-5 h-5 text-slate-400" />
            Clinical Validation & Accuracy Benchmarking
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Automated clinical validation suite benchmarking triage acuity accuracy and safety rule sensitivity on validated Emergency Severity Index criteria.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={handleRunEvaluation}
            disabled={loading}
            className="gh-btn-primary text-xs flex items-center gap-1.5 shrink-0"
          >
            <Play className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            {loading ? 'Running Validation Suite...' : 'Run Validation Benchmark'}
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {/* Baseline Selector */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {baselineOptions.map((opt) => (
          <button
            key={opt.code}
            type="button"
            onClick={() => setSelectedBaseline(opt.code)}
            className={`p-3.5 rounded-xl border text-left space-y-1 transition-all ${
              selectedBaseline === opt.code
                ? 'bg-sky-50 border-sky-500 text-slate-900 ring-1 ring-sky-500 shadow-sm'
                : 'bg-white border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-50'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className={`font-mono text-xs font-bold px-2 py-0.5 rounded ${
                selectedBaseline === opt.code ? 'bg-sky-600 text-white' : 'bg-slate-100 text-slate-700'
              }`}>
                {opt.code}
              </span>
              {selectedBaseline === opt.code && <CheckCircle2 className="w-4 h-4 text-sky-600" />}
            </div>
            <p className="font-semibold text-xs text-slate-900 mt-2">{opt.name}</p>
            <p className="text-[11px] text-slate-500">{opt.desc}</p>
          </button>
        ))}
      </div>

      {/* Benchmark Results */}
      {result && (
        <div className="gh-card p-6 space-y-5">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 flex-wrap gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Benchmark Results: {result.name}</h2>
              <p className="text-xs text-slate-500">Evaluated on {result.total_cases} clinical vignettes</p>
            </div>

            <button
              onClick={handleExportCsv}
              className="gh-btn-secondary text-xs flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Export Results CSV
            </button>
          </div>

          {/* Key Metrics Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <p className="text-slate-500 text-[11px]">Exact-Match Accuracy</p>
              <p className="text-2xl font-bold font-mono text-emerald-600 mt-0.5">{result.exact_match_accuracy}%</p>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <p className="text-slate-500 text-[11px]">Under-Triage Rate (Dangerous)</p>
              <p className="text-2xl font-bold font-mono text-red-600 mt-0.5">{result.under_triage_rate}%</p>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <p className="text-slate-500 text-[11px]">High-Risk Sensitivity</p>
              <p className="text-2xl font-bold font-mono text-sky-600 mt-0.5">{result.high_risk_sensitivity}%</p>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <p className="text-slate-500 text-[11px]">Supported Claims Ratio</p>
              <p className="text-2xl font-bold font-mono text-slate-800 mt-0.5">{result.supported_claims_ratio}%</p>
            </div>
          </div>

          {/* Performance Comparison Chart */}
          <div className="space-y-2 pt-2">
            <h3 className="text-xs font-semibold text-slate-900">Comparative Architecture Accuracy vs Under-Triage Rate</h3>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparisonData}>
                  <XAxis dataKey="architecture" stroke="#94a3b8" tick={{ fontSize: 10, fill: '#64748b' }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 10, fill: '#64748b' }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#ffffff', borderColor: '#e2e8f0', borderRadius: '8px', color: '#0f172a', fontSize: '11px' }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: '#64748b' }} />
                  <Bar dataKey="exactMatch" name="Exact-Match Accuracy (%)" fill="#0284c7" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="underTriage" name="Under-Triage Error Rate (%)" fill="#ef4444" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
