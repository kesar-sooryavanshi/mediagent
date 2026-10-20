import React, { useEffect, useState } from 'react';
import { Activity, Clock, ShieldAlert, Cpu, ArrowRight, CheckCircle2 } from 'lucide-react';
import { api } from '../services/api';
import type { AuditEvent } from '../types';

interface ActivityPageProps {
  onNavigate: (tab: string, caseId?: string) => void;
}

export const ActivityPage: React.FC<ActivityPageProps> = ({ onNavigate }) => {
  const [events, setEvents] = useState<AuditEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadActivity();
  }, []);

  const loadActivity = async () => {
    try {
      setLoading(true);
      const list = await api.getAllActivity();
      setEvents(list);
    } catch (err: any) {
      setError(err.message || 'Failed to load activity events');
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="p-6 max-w-6xl mx-auto space-y-4">
        <div className="h-7 bg-slate-100 border border-slate-200 rounded-lg w-1/4 animate-pulse" />
        {[1, 2, 3, 4, 5].map((i) => (
          <div key={i} className="h-16 bg-slate-100 border border-slate-200 rounded-lg animate-pulse" />
        ))}
      </div>
    );
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <Activity className="w-5 h-5 text-slate-400" />
            Agent Activity & Auditability Log
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Persistent audit trail of agent executions, vector retrievals, safety rules, and clinician approvals.
          </p>
        </div>

        <button
          onClick={loadActivity}
          className="gh-btn-secondary text-xs flex items-center gap-1.5"
        >
          <Clock className="w-3.5 h-3.5" /> Refresh Log
        </button>
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-xs">
          {error}
        </div>
      )}

      {/* Events Timeline */}
      <div className="gh-card overflow-hidden divide-y divide-slate-100">
        {events.length === 0 ? (
          <div className="p-8 text-center text-slate-400 text-xs">No audit events recorded yet.</div>
        ) : (
          events.map((event) => (
            <div
              key={event.id}
              className="p-4 flex items-start justify-between gap-4 text-xs hover:bg-slate-50 transition-colors"
            >
              <div className="flex items-start gap-3">
                <div
                  className={`w-7 h-7 rounded-lg border flex items-center justify-center shrink-0 ${
                    event.event_type.includes('SAFETY')
                      ? 'bg-amber-50 border-amber-200 text-amber-600'
                      : event.event_type.includes('CLINICIAN')
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-600'
                      : 'bg-sky-50 border-sky-100 text-sky-600'
                  }`}
                >
                  {event.event_type.includes('SAFETY') ? (
                    <ShieldAlert className="w-3.5 h-3.5" />
                  ) : event.event_type.includes('CLINICIAN') ? (
                    <CheckCircle2 className="w-3.5 h-3.5" />
                  ) : (
                    <Cpu className="w-3.5 h-3.5" />
                  )}
                </div>

                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold text-slate-900 text-xs">{event.event_type}</span>
                    <span className="text-slate-300">•</span>
                    <span className="text-slate-500 text-xs font-medium">{event.actor}</span>
                  </div>
                  <p className="text-slate-700 text-xs leading-relaxed">{event.description}</p>
                  <p className="text-[10px] text-slate-400 font-mono">{new Date(event.timestamp).toLocaleString()}</p>
                </div>
              </div>

              {event.case_id && (
                <button
                  onClick={() => onNavigate('assessment', event.case_id)}
                  className="gh-btn-secondary text-[11px] px-2 py-0.5 font-medium shrink-0 flex items-center gap-1"
                >
                  <span>Open Case</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
