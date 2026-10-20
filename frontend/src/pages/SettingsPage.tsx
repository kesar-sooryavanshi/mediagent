import React, { useEffect, useState } from 'react';
import {
  User, Palette, Cpu, Bot, BookOpen, ShieldCheck,
  Database, Lock, Bell, Network, Info, Save, RotateCcw,
  CheckCircle2, AlertTriangle, Play, RefreshCw, Key
} from 'lucide-react';
import { api } from '../services/api';
import type { SystemSettingsMap } from '../types';

type SectionKey =
  | 'profile'
  | 'appearance'
  | 'ai_models'
  | 'agents'
  | 'rag'
  | 'triage_safety'
  | 'database'
  | 'security'
  | 'notifications'
  | 'integrations'
  | 'system_status';

interface SectionMeta {
  id: SectionKey;
  label: string;
  icon: React.ElementType;
  description: string;
}

const SECTIONS: SectionMeta[] = [
  { id: 'profile', label: 'Profile & Account', icon: User, description: 'Clinician identity, medical credentials, and hospital affiliation.' },
  { id: 'appearance', label: 'Appearance & Preferences', icon: Palette, description: 'Theme mode, display density, and interface ergonomics.' },
  { id: 'ai_models', label: 'AI & Model Configuration', icon: Cpu, description: 'LLM providers, model architectures, temperature, and tokens.' },
  { id: 'agents', label: 'Agent Configuration', icon: Bot, description: 'Toggle multi-agent pipeline stages and consensus retry bounds.' },
  { id: 'rag', label: 'Medical Evidence & RAG', icon: BookOpen, description: 'Guidelines corpus, chunking parameters, and vector search thresholds.' },
  { id: 'triage_safety', label: 'Triage & Safety', icon: ShieldCheck, description: 'Deterministic safety gates, hypoxia cutoffs, and override rules.' },
  { id: 'database', label: 'Database & Storage', icon: Database, description: 'Relational storage engine, audit retention, and data minimization.' },
  { id: 'security', label: 'Security & Privacy', icon: Lock, description: 'HIPAA research compliance, PHI redaction, and secret protection.' },
  { id: 'notifications', label: 'Notifications', icon: Bell, description: 'Real-time alerts for ESI 1-2 critical cases and agent disputes.' },
  { id: 'integrations', label: 'Integrations', icon: Network, description: 'HL7/FHIR gateways, PACS DICOM bridge, and research sandboxes.' },
  { id: 'system_status', label: 'System Status & About', icon: Info, description: 'Platform build telemetry, MAS runtime state, and architecture.' },
];

export const SettingsPage: React.FC = () => {
  const [activeSection, setActiveSection] = useState<SectionKey>('profile');
  const [settings, setSettings] = useState<SystemSettingsMap | null>(null);
  const [formData, setFormData] = useState<Record<string, any>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);
  const [testingTarget, setTestingTarget] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<{ target: string; success: boolean; message: string } | null>(null);

  useEffect(() => {
    loadSettings();
  }, []);

  const loadSettings = async () => {
    try {
      setLoading(true);
      const data = await api.getAllSettings();
      setSettings(data);
      if (data[activeSection]) {
        setFormData(data[activeSection]);
      }
    } catch (err: any) {
      setFeedback({ type: 'error', message: err.message || 'Failed to load system settings' });
    } finally {
      setLoading(false);
    }
  };

  const handleSectionChange = (section: SectionKey) => {
    setActiveSection(section);
    setTestResult(null);
    setFeedback(null);
    if (settings && settings[section]) {
      setFormData(settings[section]);
    } else {
      setFormData({});
    }
  };

  const handleInputChange = (key: string, value: any) => {
    setFormData((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setSaving(true);
      setFeedback(null);
      const res = await api.updateSettings(activeSection, formData);
      setFeedback({ type: 'success', message: res.message || 'Settings saved successfully' });
      // Refresh local cache
      const updated = await api.getAllSettings();
      setSettings(updated);
      if (updated[activeSection]) {
        setFormData(updated[activeSection]);
      }
    } catch (err: any) {
      setFeedback({ type: 'error', message: err.message || 'Failed to save settings' });
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    if (!window.confirm(`Reset "${SECTIONS.find((s) => s.id === activeSection)?.label}" to system defaults?`)) {
      return;
    }
    try {
      setSaving(true);
      setFeedback(null);
      await api.resetSettings(activeSection);
      const updated = await api.getAllSettings();
      setSettings(updated);
      if (updated[activeSection]) {
        setFormData(updated[activeSection]);
      }
      setFeedback({ type: 'success', message: 'Category settings reset to defaults.' });
    } catch (err: any) {
      setFeedback({ type: 'error', message: err.message || 'Failed to reset settings' });
    } finally {
      setSaving(false);
    }
  };

  const handleTestConnection = async (target: string) => {
    try {
      setTestingTarget(target);
      setTestResult(null);
      const res = await api.testConnection(target);
      const isSuccess = res.status.toLowerCase() === 'connected' || res.status.toLowerCase() === 'online' || res.status.toLowerCase() === 'active';
      setTestResult({ target, success: isSuccess, message: res.message });
    } catch (err: any) {
      setTestResult({ target, success: false, message: err.message || 'Connection test failed' });
    } finally {
      setTestingTarget(null);
    }
  };

  if (loading) {
    return (
      <div className="p-8 max-w-6xl mx-auto space-y-4">
        <div className="h-8 w-64 bg-slate-100 rounded animate-pulse" />
        <div className="h-96 bg-white border border-slate-200 rounded-xl animate-pulse" />
      </div>
    );
  }

  const currentMeta = SECTIONS.find((s) => s.id === activeSection)!;
  const CurrentIcon = currentMeta.icon;

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Title Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            Settings & Research Governance
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Configure research AI models, deterministic triage thresholds, RAG parameters, and security policies.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={loadSettings}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
            title="Reload settings from database"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Reload
          </button>
        </div>
      </div>

      {/* Feedback Toast */}
      {feedback && (
        <div
          className={`p-3.5 rounded-lg border text-xs flex items-center gap-2 ${
            feedback.type === 'success'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
              : 'bg-red-50 border-red-200 text-red-600'
          }`}
        >
          {feedback.type === 'success' ? (
            <CheckCircle2 className="w-4 h-4 shrink-0" />
          ) : (
            <AlertTriangle className="w-4 h-4 shrink-0" />
          )}
          <span>{feedback.message}</span>
        </div>
      )}

      {/* Settings Layout: Left Navigation + Right Content */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 items-start">
        {/* Subsection Navigation */}
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden p-1.5 space-y-0.5 shadow-sm">
          {SECTIONS.map((sec) => {
            const Icon = sec.icon;
            const isCurrent = activeSection === sec.id;
            return (
              <button
                key={sec.id}
                onClick={() => handleSectionChange(sec.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs rounded-lg font-medium text-left transition-colors ${
                  isCurrent
                    ? 'bg-sky-50 text-sky-700 font-semibold border border-sky-200'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 shrink-0 ${isCurrent ? 'text-sky-600' : 'text-slate-400'}`} />
                <span className="truncate">{sec.label}</span>
              </button>
            );
          })}
        </div>

        {/* Content Form Area */}
        <div className="lg:col-span-3 space-y-6">
          <div className="gh-card p-6">
            <div className="flex items-center justify-between pb-4 border-b border-slate-100 mb-5">
              <div className="flex items-center gap-3">
                <div className="p-2 rounded-lg bg-sky-50 border border-sky-100 text-sky-600">
                  <CurrentIcon className="w-4 h-4" />
                </div>
                <div>
                  <h2 className="text-sm font-bold text-slate-900">{currentMeta.label}</h2>
                  <p className="text-xs text-slate-500">{currentMeta.description}</p>
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex items-center gap-2">
                {activeSection !== 'system_status' && (
                  <>
                    <button
                      type="button"
                      onClick={handleReset}
                      disabled={saving}
                      className="gh-btn-secondary text-xs flex items-center gap-1.5"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Reset
                    </button>
                    <button
                      type="button"
                      onClick={handleSave}
                      disabled={saving}
                      className="gh-btn-primary text-xs flex items-center gap-1.5"
                    >
                      <Save className="w-3.5 h-3.5" />
                      {saving ? 'Saving...' : 'Save Changes'}
                    </button>
                  </>
                )}
              </div>
            </div>

            {/* FORM RENDER BASED ON ACTIVE SECTION */}
            <form onSubmit={handleSave} className="space-y-4">
              {/* 1. Profile & Account */}
              {activeSection === 'profile' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Full Name & Title</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.full_name || ''}
                      onChange={(e) => handleInputChange('full_name', e.target.value)}
                    />
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Email Address</label>
                    <input
                      type="email"
                      className="gh-input"
                      value={formData.email || ''}
                      onChange={(e) => handleInputChange('email', e.target.value)}
                    />
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Role</label>
                    <select
                      className="gh-input"
                      value={formData.role || 'CLINICIAN'}
                      onChange={(e) => handleInputChange('role', e.target.value)}
                    >
                      <option value="CLINICIAN">Attending Physician (CLINICIAN)</option>
                      <option value="RESEARCHER">Clinical AI Researcher (RESEARCHER)</option>
                      <option value="ADMIN">System Administrator (ADMIN)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">License / NPI Number</label>
                    <input
                      type="text"
                      className="gh-input font-mono"
                      value={formData.license_number || ''}
                      onChange={(e) => handleInputChange('license_number', e.target.value)}
                    />
                  </div>

                  <div className="md:col-span-2">
                    <label className="block text-slate-500 mb-1 font-medium">Department</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.department || ''}
                      onChange={(e) => handleInputChange('department', e.target.value)}
                    />
                  </div>

                  <div className="md:col-span-2">
                    <label className="block text-slate-500 mb-1 font-medium">Hospital / Academic Medical Center</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.institution || ''}
                      onChange={(e) => handleInputChange('institution', e.target.value)}
                    />
                  </div>
                </div>
              )}

              {/* 2. Appearance & Preferences */}
              {activeSection === 'appearance' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Interface Color Theme</label>
                    <select
                      className="gh-input"
                      value={formData.theme || 'light'}
                      onChange={(e) => handleInputChange('theme', e.target.value)}
                    >
                      <option value="light">Medical Clean Light (Default - Blue/Sky)</option>
                      <option value="dark">Charcoal Dark Mode</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Data Table & Form Density</label>
                    <select
                      className="gh-input"
                      value={formData.density || 'compact'}
                      onChange={(e) => handleInputChange('density', e.target.value)}
                    >
                      <option value="compact">Compact (Clinical Research View)</option>
                      <option value="comfortable">Comfortable (Standard)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Font Family</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.font_family || 'Inter / JetBrains Mono'}
                      onChange={(e) => handleInputChange('font_family', e.target.value)}
                    />
                  </div>

                  <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg space-y-2">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.show_breadcrumbs ?? true}
                        onChange={(e) => handleInputChange('show_breadcrumbs', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">Display Breadcrumbs in Top Navigation Bar</span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.show_keyboard_shortcuts ?? true}
                        onChange={(e) => handleInputChange('show_keyboard_shortcuts', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">Enable Hotkey Quick Navigation (1-9, Esc)</span>
                    </label>
                  </div>
                </div>
              )}

              {/* 3. AI & Model Configuration */}
              {activeSection === 'ai_models' && (
                <div className="space-y-4 text-xs">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">LLM Provider Backend</label>
                      <select
                        className="gh-input"
                        value={formData.provider || 'mock'}
                        onChange={(e) => handleInputChange('provider', e.target.value)}
                      >
                        <option value="mock">Built-in Clinical Reasoning Engine</option>
                        <option value="openai">OpenAI API (GPT-4o / GPT-4o-mini)</option>
                        <option value="anthropic">Anthropic API (Claude 3.5 Sonnet)</option>
                        <option value="gemini">Google Gemini 1.5 Pro</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Active Foundation Model</label>
                      <input
                        type="text"
                        className="gh-input font-mono"
                        value={formData.active_model || 'gpt-4o-mini'}
                        onChange={(e) => handleInputChange('active_model', e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Sampling Temperature</label>
                      <input
                        type="number"
                        step="0.05"
                        min="0"
                        max="1"
                        className="gh-input"
                        value={formData.temperature ?? 0.2}
                        onChange={(e) => handleInputChange('temperature', parseFloat(e.target.value))}
                      />
                      <span className="text-[10px] text-slate-400">Lower = deterministic medical responses</span>
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Max Generation Tokens</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.max_tokens ?? 2048}
                        onChange={(e) => handleInputChange('max_tokens', parseInt(e.target.value, 10))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Context Window (tokens)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.context_window ?? 16000}
                        onChange={(e) => handleInputChange('context_window', parseInt(e.target.value, 10))}
                      />
                    </div>
                  </div>

                  {/* API Key (Secret Handling) */}
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium flex items-center gap-1.5">
                      <Key className="w-3.5 h-3.5" />
                      Provider API Key (Masked & Encrypted on Server)
                    </label>
                    <input
                      type="password"
                      placeholder="Enter new API key to update..."
                      className="gh-input font-mono"
                      value={formData.api_key || ''}
                      onChange={(e) => handleInputChange('api_key', e.target.value)}
                    />
                    <p className="text-[10px] text-slate-400 mt-1">
                      Value is stored securely in backend storage. Leave as <code className="text-slate-700 font-semibold">••••••••</code> to keep existing key.
                    </p>
                  </div>

                  {/* Connection Test */}
                  <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
                    <button
                      type="button"
                      onClick={() => handleTestConnection('llm')}
                      disabled={testingTarget === 'llm'}
                      className="gh-btn-secondary text-xs flex items-center gap-1.5"
                    >
                      <Play className="w-3 h-3 text-emerald-600" />
                      {testingTarget === 'llm' ? 'Testing Provider...' : 'Test LLM Connection'}
                    </button>

                    {testResult && testResult.target === 'llm' && (
                      <span className={`text-xs ${testResult.success ? 'text-emerald-600' : 'text-red-600'}`}>
                        {testResult.message}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* 4. Agent Configuration */}
              {activeSection === 'agents' && (
                <div className="space-y-4 text-xs">
                  <p className="text-slate-500">
                    Enable or disable discrete stages in the multi-agent clinical pipeline. Disabling an agent falls back to deterministic rule evaluations.
                  </p>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {[
                      { key: 'agent_a_enabled', label: 'Agent A: Patient Intake & Extraction', desc: 'Parses vitals, demographics, and symptom timeline' },
                      { key: 'agent_b_enabled', label: 'Agent B: Deterministic Red-Flag Safety Gate', desc: 'Identifies ESI-1 emergency signs & physiological crash' },
                      { key: 'agent_c_enabled', label: 'Agent C: Evidence Retrieval (RAG)', desc: 'Pulls clinical guideline evidence from ESI corpus' },
                      { key: 'agent_d_enabled', label: 'Agent D: Multi-Criteria Clinical Reasoner', desc: 'Applies Bayesian likelihood and ESI level decisioning' },
                      { key: 'agent_e_enabled', label: 'Agent E: Cross-Agent Consensus Validator', desc: 'Audits consistency, checks discrepancies and contradictions' },
                      { key: 'agent_f_enabled', label: 'Agent F: SBAR Report & Citation Generator', desc: 'Constructs structured SBAR reports with inline citations' },
                    ].map((agent) => (
                      <div key={agent.key} className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                        <label className="flex items-start gap-2.5 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={formData[agent.key] ?? true}
                            onChange={(e) => handleInputChange(agent.key, e.target.checked)}
                            className="mt-0.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                          />
                          <div>
                            <span className="font-semibold text-slate-900 block">{agent.label}</span>
                            <span className="text-[11px] text-slate-500">{agent.desc}</span>
                          </div>
                        </label>
                      </div>
                    ))}
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Max Consensus Dispute Retries</label>
                      <input
                        type="number"
                        min="1"
                        max="5"
                        className="gh-input"
                        value={formData.max_retries ?? 2}
                        onChange={(e) => handleInputChange('max_retries', parseInt(e.target.value, 10))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Agent Confidence Threshold (0.0 - 1.0)</label>
                      <input
                        type="number"
                        step="0.05"
                        min="0.5"
                        max="0.99"
                        className="gh-input"
                        value={formData.confidence_threshold ?? 0.75}
                        onChange={(e) => handleInputChange('confidence_threshold', parseFloat(e.target.value))}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* 5. Medical Evidence & RAG */}
              {activeSection === 'rag' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Clinical Guidelines Corpus</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.corpus_name || 'ESI Handbook v4 + AHA/ACC 2021 + Sepsis-3'}
                      onChange={(e) => handleInputChange('corpus_name', e.target.value)}
                    />
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Top-K Passages Retrieved</label>
                      <input
                        type="number"
                        min="1"
                        max="20"
                        className="gh-input"
                        value={formData.top_k ?? 5}
                        onChange={(e) => handleInputChange('top_k', parseInt(e.target.value, 10))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Minimum Cosine Similarity (0.0 - 1.0)</label>
                      <input
                        type="number"
                        step="0.05"
                        min="0.4"
                        max="0.95"
                        className="gh-input"
                        value={formData.min_similarity ?? 0.65}
                        onChange={(e) => handleInputChange('min_similarity', parseFloat(e.target.value))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Chunk Size (tokens)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.chunk_size ?? 512}
                        onChange={(e) => handleInputChange('chunk_size', parseInt(e.target.value, 10))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Chunk Overlap (tokens)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.chunk_overlap ?? 64}
                        onChange={(e) => handleInputChange('chunk_overlap', parseInt(e.target.value, 10))}
                      />
                    </div>
                  </div>

                  <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.hybrid_search ?? true}
                        onChange={(e) => handleInputChange('hybrid_search', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900 font-medium">
                        Enable Hybrid Retrieval (Dense Vector Cosine + BM25 Sparse Keyword Matching)
                      </span>
                    </label>
                  </div>

                  {/* Test Vector Store */}
                  <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
                    <button
                      type="button"
                      onClick={() => handleTestConnection('vector_store')}
                      disabled={testingTarget === 'vector_store'}
                      className="gh-btn-secondary text-xs flex items-center gap-1.5"
                    >
                      <Play className="w-3 h-3 text-emerald-600" />
                      {testingTarget === 'vector_store' ? 'Testing Vector Store...' : 'Test Vector Index'}
                    </button>

                    {testResult && testResult.target === 'vector_store' && (
                      <span className={`text-xs ${testResult.success ? 'text-emerald-600' : 'text-red-600'}`}>
                        {testResult.message}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* 6. Triage & Safety */}
              {activeSection === 'triage_safety' && (
                <div className="space-y-4 text-xs">
                  <div className="p-3.5 bg-amber-50 border border-amber-200 rounded-lg text-amber-800 text-xs">
                    <strong>Critical Research Safety Rules:</strong> Deterministic safety protocols supersede LLM agent output and guarantee emergency flags for crash vitals.
                  </div>

                  <div className="space-y-2">
                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.deterministic_gate_active ?? true}
                        onChange={(e) => handleInputChange('deterministic_gate_active', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Active Deterministic Red-Flag Safety Gate (Forces Immediate ESI-1 on Cardiac Arrest / Unresponsive)
                      </span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.mandatory_high_risk_escalation ?? true}
                        onChange={(e) => handleInputChange('mandatory_high_risk_escalation', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Mandatory Escalation to ESI-2 for Severe Confusion or Sepsis qSOFA criteria
                      </span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.acs_chest_pain_protocol ?? true}
                        onChange={(e) => handleInputChange('acs_chest_pain_protocol', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Acute Coronary Syndrome (ACS) Protocol: High-risk chest pain never downgraded below ESI-2
                      </span>
                    </label>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Hypoxia Threshold (SpO2 %)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.hypoxia_threshold ?? 92.0}
                        onChange={(e) => handleInputChange('hypoxia_threshold', parseFloat(e.target.value))}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Severe Hypoxia Threshold (SpO2 %)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.severe_hypoxia_threshold ?? 88.0}
                        onChange={(e) => handleInputChange('severe_hypoxia_threshold', parseFloat(e.target.value))}
                      />
                    </div>
                  </div>

                  <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.require_physician_override_reason ?? true}
                        onChange={(e) => handleInputChange('require_physician_override_reason', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Require mandatory written rationale when a clinician overrides AI triage recommendations
                      </span>
                    </label>
                  </div>
                </div>
              )}

              {/* 7. Database & Storage */}
              {activeSection === 'database' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Relational Engine</label>
                    <input
                      type="text"
                      disabled
                      className="gh-input font-mono opacity-80"
                      value={formData.database_type || 'Relational Storage (Production SQL Engine)'}
                    />
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Automated Backup Cadence</label>
                      <input
                        type="text"
                        className="gh-input"
                        value={formData.backup_frequency || 'Daily at 02:00 UTC'}
                        onChange={(e) => handleInputChange('backup_frequency', e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">Audit Log Retention (Days)</label>
                      <input
                        type="number"
                        className="gh-input"
                        value={formData.audit_retention_days ?? 365}
                        onChange={(e) => handleInputChange('audit_retention_days', parseInt(e.target.value, 10))}
                      />
                    </div>
                  </div>

                  <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.data_minimization ?? true}
                        onChange={(e) => handleInputChange('data_minimization', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Enable Data Minimization (Purge ephemeral scratchpad reasoning tokens after report finalization)
                      </span>
                    </label>
                  </div>

                  {/* Test Database */}
                  <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
                    <button
                      type="button"
                      onClick={() => handleTestConnection('database')}
                      disabled={testingTarget === 'database'}
                      className="gh-btn-secondary text-xs flex items-center gap-1.5"
                    >
                      <Play className="w-3 h-3 text-emerald-600" />
                      {testingTarget === 'database' ? 'Checking DB...' : 'Test DB Connection'}
                    </button>

                    {testResult && testResult.target === 'database' && (
                      <span className={`text-xs ${testResult.success ? 'text-emerald-600' : 'text-red-600'}`}>
                        {testResult.message}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* 8. Security & Privacy */}
              {activeSection === 'security' && (
                <div className="space-y-4 text-xs">
                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Session Inactivity Timeout (Minutes)</label>
                    <input
                      type="number"
                      className="gh-input"
                      value={formData.session_timeout_minutes ?? 480}
                      onChange={(e) => handleInputChange('session_timeout_minutes', parseInt(e.target.value, 10))}
                    />
                  </div>

                  <div className="space-y-2">
                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.deidentification_mode ?? true}
                        onChange={(e) => handleInputChange('deidentification_mode', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        HIPAA Safe Harbor De-identification Mode (Replaces patient names with synthetic pseudonyms)
                      </span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.restrict_raw_phi ?? true}
                        onChange={(e) => handleInputChange('restrict_raw_phi', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Restrict Raw PHI in Agent Prompts & Logs
                      </span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.mask_api_keys ?? true}
                        onChange={(e) => handleInputChange('mask_api_keys', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Mask API credentials in REST API responses
                      </span>
                    </label>
                  </div>
                </div>
              )}

              {/* 9. Notifications */}
              {activeSection === 'notifications' && (
                <div className="space-y-4 text-xs">
                  <div className="space-y-2">
                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.alert_on_esi_1_2 ?? true}
                        onChange={(e) => handleInputChange('alert_on_esi_1_2', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Critical Triage Alert Banner: Immediately pop alert upon ESI-1 or ESI-2 assessment
                      </span>
                    </label>

                    <label className="flex items-center gap-2 cursor-pointer p-2 bg-slate-50 border border-slate-100 rounded-lg">
                      <input
                        type="checkbox"
                        checked={formData.notify_on_agent_disagreement ?? true}
                        onChange={(e) => handleInputChange('notify_on_agent_disagreement', e.target.checked)}
                        className="rounded border-slate-300 text-sky-600 focus:ring-sky-500"
                      />
                      <span className="text-slate-900">
                        Flag Agent Consensus Disagreements in the Clinician Review Queue
                      </span>
                    </label>
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Email Digest Cadence</label>
                    <input
                      type="text"
                      className="gh-input"
                      value={formData.email_digest || 'Immediate for High-Risk'}
                      onChange={(e) => handleInputChange('email_digest', e.target.value)}
                    />
                  </div>

                  <div>
                    <label className="block text-slate-500 mb-1 font-medium">Research Webhook Notification Endpoint</label>
                    <input
                      type="text"
                      className="gh-input font-mono"
                      value={formData.slack_webhook || 'Configured (Simulated)'}
                      onChange={(e) => handleInputChange('slack_webhook', e.target.value)}
                    />
                  </div>
                </div>
              )}

              {/* 10. Integrations */}
              {activeSection === 'integrations' && (
                <div className="space-y-4 text-xs">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">HL7 FHIR R4 Ingress Gateway</label>
                      <input
                        type="text"
                        className="gh-input"
                        value={formData.hl7_fhir_gateway || 'Ready / Standby'}
                        onChange={(e) => handleInputChange('hl7_fhir_gateway', e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">PACS / DICOM Image Metadata Bridge</label>
                      <input
                        type="text"
                        className="gh-input"
                        value={formData.pacs_dicom_bridge || 'Standby / Research Mode'}
                        onChange={(e) => handleInputChange('pacs_dicom_bridge', e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">PubMed MeSH Sync Endpoint</label>
                      <input
                        type="text"
                        className="gh-input"
                        value={formData.pubmed_mesh_sync || 'Active'}
                        onChange={(e) => handleInputChange('pubmed_mesh_sync', e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="block text-slate-500 mb-1 font-medium">EHR Synthetic Sandbox</label>
                      <input
                        type="text"
                        className="gh-input font-mono"
                        value={formData.ehr_sandbox || 'Simulated FHIR R4'}
                        onChange={(e) => handleInputChange('ehr_sandbox', e.target.value)}
                      />
                    </div>
                  </div>

                  {/* Test FHIR Gateway */}
                  <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
                    <button
                      type="button"
                      onClick={() => handleTestConnection('fhir')}
                      disabled={testingTarget === 'fhir'}
                      className="gh-btn-secondary text-xs flex items-center gap-1.5"
                    >
                      <Play className="w-3 h-3 text-emerald-600" />
                      {testingTarget === 'fhir' ? 'Checking Sandbox...' : 'Ping FHIR Sandbox'}
                    </button>

                    {testResult && testResult.target === 'fhir' && (
                      <span className={`text-xs ${testResult.success ? 'text-emerald-600' : 'text-red-600'}`}>
                        {testResult.message}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* 11. System Status & About */}
              {activeSection === 'system_status' && (
                <div className="space-y-4 text-xs">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                      <span className="text-slate-500 block">Platform Version</span>
                      <span className="text-sm font-bold text-slate-900 font-mono mt-0.5 block">
                        {formData.version || '1.0.0'}
                      </span>
                    </div>

                    <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                      <span className="text-slate-500 block">Build Release Date</span>
                      <span className="text-sm font-bold text-slate-900 font-mono mt-0.5 block">
                        {formData.build_date || '2026-10-18'}
                      </span>
                    </div>

                    <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                      <span className="text-slate-500 block">Environment</span>
                      <span className="text-sm font-bold text-slate-900 mt-0.5 block">
                        {formData.environment || 'Production Clinical Decision Support'}
                      </span>
                    </div>

                    <div className="p-3 bg-slate-50 border border-slate-100 rounded-lg">
                      <span className="text-slate-500 block">Multi-Agent System Architecture</span>
                      <span className="text-sm font-bold text-slate-900 mt-0.5 block">
                        {formData.architecture || 'LangGraph Multi-Agent Healthcare MAS (6 Specialized Nodes)'}
                      </span>
                    </div>
                  </div>

                  <div className="p-4 bg-slate-50 border border-slate-100 rounded-lg space-y-2">
                    <h3 className="font-semibold text-slate-900">Institutional Clinical Advisory & Policy</h3>
                    <p className="text-[11px] text-slate-500 leading-relaxed">
                      MediAgent is a Clinical Decision Support (CDS) platform designed for healthcare emergency medicine acuity triage assistance. Intended for use by qualified healthcare providers to supplement clinical assessments. All algorithmic triage recommendations, vital sign evaluations, and generated clinical summaries require direct review and final authorization by a licensed medical clinician.
                    </p>
                  </div>
                </div>
              )}
            </form>
          </div>
        </div>
      </div>
    </div>
  );
};
