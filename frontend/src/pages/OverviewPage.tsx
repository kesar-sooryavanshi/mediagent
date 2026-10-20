import React, { useEffect, useState } from 'react';
import {
  Users, Clock, CheckCircle2, Cpu, BookOpen,
  ArrowRight, Sparkles, Activity
} from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { api } from '../services/api';
import type { DashboardSummary } from '../types';

interface OverviewPageProps {
  onNavigate: (tab: string, caseId?: string) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadDashboard();
  }, []);

  const loadDashboard = async () => {
    try {
      setLoading(true);
      const res = await api.getDashboardSummary();
      setData(res);
      setError(null);
    } catch (err: any) {
      setError(err.message || 'Failed to load dashboard data');
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="p-6 max-w-7xl mx-auto space-y-6">
        <div className="h-28 bg-white border border-slate-200 rounded-xl animate-pulse" />
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-24 bg-white border border-slate-200 rounded-xl animate-pulse" />
          ))}
        </div>
        <div className="h-64 bg-white border border-slate-200 rounded-xl animate-pulse" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="p-6 max-w-7xl mx-auto">
        <div className="p-4 bg-red-50 border border-red-200 rounded-xl text-red-700 text-xs">
          <p className="font-semibold text-sm">Dashboard Load Error</p>
          <p className="mt-1">{error}</p>
          <button
            onClick={loadDashboard}
            className="mt-3 px-3 py-1.5 gh-btn-danger text-xs font-semibold"
          >
            Retry Connection
          </button>
        </div>
      </div>
    );
  }

  const esiChartData = [
    { name: 'ESI 1', label: 'Level 1 (Immediate)', count: data.esi_distribution['Level 1 (Immediate)'] || 0, color: '#ef4444' },
    { name: 'ESI 2', label: 'Level 2 (Emergent)', count: data.esi_distribution['Level 2 (Emergent)'] || 0, color: '#f59e0b' },
    { name: 'ESI 3', label: 'Level 3 (Urgent)', count: data.esi_distribution['Level 3 (Urgent)'] || 0, color: '#eab308' },
    { name: 'ESI 4', label: 'Level 4 (Less Urgent)', count: data.esi_distribution['Level 4 (Less Urgent)'] || 0, color: '#94a3b8' },
    { name: 'ESI 5', label: 'Level 5 (Non-Urgent)', count: data.esi_distribution['Level 5 (Non-Urgent)'] || 0, color: '#22c55e' },
  ];

  return (
    <div className="p-6 space-y-6 max-w-7xl mx-auto">
      {/* Banner Card */}
      <div className="bg-gradient-to-r from-sky-600 to-blue-700 p-6 rounded-xl shadow-lg shadow-sky-500/15 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="space-y-2 max-w-2xl">
          <div className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded text-xs font-medium bg-white/15 text-white/90 backdrop-blur-sm">
            <Sparkles className="w-3.5 h-3.5 text-white" />
            <span>Multi-Agent Triage & RAG Evidence Architecture</span>
          </div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            MediAgent Clinical Decision Support & Triage Intelligence
          </h1>
          <p className="text-xs text-sky-100 leading-relaxed">
            Real-time patient intake, 6-agent orchestrated acuity assessment, vector guideline retrieval, deterministic safety verification, and evidence-grounded report drafting.
          </p>
        </div>

        <div className="flex flex-wrap gap-2.5">
          <button
            onClick={() => onNavigate('scanner')}
            className="px-3.5 py-2 bg-white text-sky-800 font-semibold rounded-lg text-xs flex items-center gap-1.5 hover:bg-sky-50 transition-colors shadow-md"
          >
            <span>Research Scanner</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => onNavigate('gbm_lab')}
            className="px-3.5 py-2 bg-indigo-900/40 text-white font-semibold rounded-lg text-xs flex items-center gap-1.5 hover:bg-indigo-900/60 transition-colors backdrop-blur-sm border border-white/20"
          >
            <span>GBM + XAI Lab</span>
          </button>
          <button
            onClick={() => onNavigate('intake')}
            className="px-3.5 py-2 bg-white/15 text-white font-semibold rounded-lg text-xs flex items-center gap-1.5 hover:bg-white/25 transition-colors backdrop-blur-sm border border-white/20"
          >
            <span>Patient Intake</span>
          </button>
        </div>
      </div>


      {/* Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="gh-card p-4 flex items-center justify-between">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">Total Cases</p>
            <p className="text-2xl font-bold text-slate-900 mt-0.5 font-mono">{data.metrics.total_cases}</p>
            <p className="text-[10px] text-slate-400 mt-0.5">Database records</p>
          </div>
          <div className="w-10 h-10 rounded-lg bg-sky-50 border border-sky-100 text-sky-600 flex items-center justify-center">
            <Users className="w-5 h-5" />
          </div>
        </div>

        <div className="gh-card p-4 flex items-center justify-between">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">Awaiting Review</p>
            <p className="text-2xl font-bold text-amber-600 mt-0.5 font-mono">{data.metrics.cases_awaiting_review}</p>
            <p className="text-[10px] text-slate-400 mt-0.5">Clinician queue</p>
          </div>
          <div className="w-10 h-10 rounded-lg bg-amber-50 border border-amber-100 text-amber-600 flex items-center justify-center">
            <Clock className="w-5 h-5" />
          </div>
        </div>

        <div className="gh-card p-4 flex items-center justify-between">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">Completed Assessments</p>
            <p className="text-2xl font-bold text-emerald-600 mt-0.5 font-mono">{data.metrics.completed_assessments}</p>
            <p className="text-[10px] text-slate-400 mt-0.5">Evaluated by 6 Agents</p>
          </div>
          <div className="w-10 h-10 rounded-lg bg-emerald-50 border border-emerald-100 text-emerald-600 flex items-center justify-center">
            <CheckCircle2 className="w-5 h-5" />
          </div>
        </div>

        <div className="gh-card p-4 flex items-center justify-between">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">Evidence Chunks</p>
            <p className="text-2xl font-bold text-slate-900 mt-0.5 font-mono">{data.metrics.evidence_chunks_count}</p>
            <p className="text-[10px] text-slate-400 mt-0.5">Indexed guidelines</p>
          </div>
          <div className="w-10 h-10 rounded-lg bg-violet-50 border border-violet-100 text-violet-600 flex items-center justify-center">
            <BookOpen className="w-5 h-5" />
          </div>
        </div>
      </div>

      {/* Main Content Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ESI Distribution Chart */}
        <div className="lg:col-span-2 gh-card p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">ESI Acuity Distribution</h3>
              <p className="text-[11px] text-slate-500">Breakdown of active cases by Emergency Severity Index level</p>
            </div>
            <span className="text-[10px] font-mono bg-slate-100 text-slate-600 border border-slate-200 px-2 py-0.5 rounded">
              Live Query
            </span>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={esiChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis allowDecimals={false} stroke="#94a3b8" tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  formatter={(val: any, _: any, item: any) => [val, item.payload.label]}
                  contentStyle={{ backgroundColor: '#ffffff', borderColor: '#e2e8f0', borderRadius: '8px', color: '#0f172a', fontSize: '11px' }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {esiChartData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Multi-Agent System Engine Status */}
        <div className="gh-card p-5 space-y-4">
          <div className="pb-3 border-b border-slate-100">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-slate-400" />
              Active Agent Pipeline
            </h3>
            <p className="text-[11px] text-slate-500">6 discrete specialized clinical reasoning nodes</p>
          </div>

          <div className="space-y-2">
            {[
              { code: 'Agent A', name: 'Intake & Information Extraction', status: 'READY' },
              { code: 'Agent B', name: 'Triage Acuity (ESI 1-5)', status: 'READY' },
              { code: 'Agent C', name: 'Safety & Red-Flag Gate', status: 'READY (Rule-Based)' },
              { code: 'Agent D', name: 'Medical Evidence Retrieval', status: 'READY (RAG)' },
              { code: 'Agent E', name: 'Critic & Consensus Verification', status: 'READY' },
              { code: 'Agent F', name: 'Clinical Report Generation', status: 'READY' },
            ].map((agent, i) => (
              <div key={i} className="flex items-center justify-between p-2 rounded-lg bg-slate-50 border border-slate-100 text-xs">
                <div>
                  <span className="font-semibold text-slate-900 mr-1.5">{agent.code}</span>
                  <span className="text-slate-500 text-[11px] block sm:inline">{agent.name}</span>
                </div>
                <span className="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 font-mono text-[10px] shrink-0">
                  {agent.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Recent Activity Timeline */}
      <div className="gh-card p-5 space-y-3">
        <div className="flex items-center justify-between pb-3 border-b border-slate-100">
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <Activity className="w-4 h-4 text-slate-400" />
            Recent Workflow Audit Events
          </h3>
          <button
            onClick={() => onNavigate('activity')}
            className="text-xs font-medium text-sky-600 hover:text-sky-800 flex items-center gap-1 transition-colors"
          >
            <span>View Full Timeline</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="divide-y divide-slate-100">
          {data.recent_activity.length === 0 ? (
            <p className="text-xs text-slate-400 py-4">No recent activity recorded.</p>
          ) : (
            data.recent_activity.map((act) => (
              <div key={act.id} className="py-2.5 flex items-center justify-between text-xs">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-slate-900 text-[11px]">{act.event_type}</span>
                    <span className="text-slate-300">•</span>
                    <span className="text-slate-500 text-[11px]">{act.actor}</span>
                  </div>
                  <p className="text-slate-500 text-[11px]">{act.description}</p>
                </div>
                {act.case_id && (
                  <button
                    onClick={() => onNavigate('assessment', act.case_id)}
                    className="gh-btn-secondary text-[11px] px-2 py-0.5 font-medium ml-2 shrink-0"
                  >
                    Open Case
                  </button>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
