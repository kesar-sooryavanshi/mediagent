import React, { useEffect, useState } from 'react';
import {
  Binary, Play, TrendingUp, Sliders, CheckCircle2,
  FileSpreadsheet, Download, Layers,
  AlertCircle, UserCheck
} from 'lucide-react';

import { api } from '../services/api';
import type { GBMExperiment } from '../types';

export const GBMLabPage: React.FC = () => {
  const [experiments, setExperiments] = useState<GBMExperiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>('');
  const [experiment, setExperiment] = useState<GBMExperiment | null>(null);

  // Training form parameters
  const [expName, setExpName] = useState<string>('Clinical Triage Acuity GBM');
  const [datasetName, setDatasetName] = useState<'clinical_triage' | 'heart_disease'>('clinical_triage');
  const [nEstimators, setNEstimators] = useState<number>(100);
  const [learningRate, setLearningRate] = useState<number>(0.08);
  const [maxDepth, setMaxDepth] = useState<number>(4);
  const [subsample, setSubsample] = useState<number>(0.85);
  const [optimizeHyperparams, setOptimizeHyperparams] = useState<boolean>(true);

  // Patient profile selector for LIME
  const [selectedPatientIdx, setSelectedPatientIdx] = useState<number>(0);

  // Loading & Export
  const [loading, setLoading] = useState<boolean>(false);
  const [exportLoading, setExportLoading] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  useEffect(() => {
    loadExperiments();
  }, []);

  const loadExperiments = async () => {
    try {
      const list = await api.getGBMExperiments();
      setExperiments(list);
      if (list.length > 0) {
        setSelectedExpId(list[0].id);
        setExperiment(list[0]);
      }
    } catch (err: any) {
      console.error('Failed to load GBM experiments:', err);
    }
  };

  const handleSelectExp = (expId: string) => {
    setSelectedExpId(expId);
    const found = experiments.find((e) => e.id === expId);
    if (found) {
      setExperiment(found);
      setSelectedPatientIdx(0);
    }
  };

  const handleTrainModel = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setLoading(true);
      setStatusMessage(null);
      const res = await api.trainGBM({
        name: expName,
        dataset_name: datasetName,
        n_estimators: nEstimators,
        learning_rate: learningRate,
        max_depth: maxDepth,
        subsample: subsample,
        optimize_hyperparams: optimizeHyperparams,
      });

      setStatusMessage({
        type: 'success',
        text: `Trained GBM model successfully! Baseline AUROC: ${res.baseline_metrics?.auroc} -> Tuned: ${res.tuned_metrics?.auroc} (+${res.metrics_delta?.auroc_delta_pct}%)`
      });

      await loadExperiments();
      setSelectedExpId(res.id);
      setExperiment(res);
      setSelectedPatientIdx(0);
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'GBM model training failed' });
    } finally {
      setLoading(false);
    }
  };

  const handleExportPdf = async () => {
    if (!experiment) return;
    try {
      setExportLoading(true);
      const res = await api.exportPdfReport({ experiment_id: experiment.id });
      window.open(api.getReportDownloadUrl(res.id), '_blank');
      setStatusMessage({ type: 'success', text: 'Downloaded PDF Experiment Report' });
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to export PDF' });
    } finally {
      setExportLoading(false);
    }
  };

  const handleExportExcel = async () => {
    if (!experiment) return;
    try {
      setExportLoading(true);
      const res = await api.exportExcelReport({ experiment_id: experiment.id });
      window.open(api.getReportDownloadUrl(res.id), '_blank');
      setStatusMessage({ type: 'success', text: 'Downloaded Excel Model Audit Spreadsheet' });
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to export Excel' });
    } finally {
      setExportLoading(false);
    }
  };

  const activePatient = experiment?.sample_explanations?.[selectedPatientIdx] || experiment?.sample_explanations?.[0];

  return (
    <div className="p-4 md:p-6 max-w-7xl mx-auto space-y-6">
      {/* Header Banner */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-indigo-100 text-indigo-800 border border-indigo-200">
              GRADIENT BOOSTED MACHINES
            </span>
            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-teal-100 text-teal-800 border border-teal-200">
              SHAP & LIME EXPLAINABILITY
            </span>
          </div>
          <h1 className="text-xl md:text-2xl font-bold text-slate-900 mt-2 flex items-center gap-2">
            <Binary className="w-6 h-6 text-indigo-600" />
            GBM + XAI Laboratory & Model Optimization
          </h1>
          <p className="text-xs md:text-sm text-slate-500 mt-1">
            Real model training, cross-validated hyperparameter optimization, and axiomatic SHAP/LIME post-hoc explanations on clinical cohorts.
          </p>
        </div>

        {/* Action buttons */}
        <div className="flex items-center gap-2 flex-wrap">
          <button
            onClick={handleExportPdf}
            disabled={!experiment || exportLoading}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Export Experiment PDF
          </button>
          <button
            onClick={handleExportExcel}
            disabled={!experiment || exportLoading}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600" />
            Export Excel Audit
          </button>
        </div>
      </div>

      {/* Status Toasts */}
      {statusMessage && (
        <div
          className={`p-3.5 rounded-xl border text-xs flex items-center justify-between ${
            statusMessage.type === 'success'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : 'bg-red-50 border-red-200 text-red-800'
          }`}
        >
          <div className="flex items-center gap-2">
            {statusMessage.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            ) : (
              <AlertCircle className="w-4 h-4 text-red-600 shrink-0" />
            )}
            <span>{statusMessage.text}</span>
          </div>
          <button
            onClick={() => setStatusMessage(null)}
            className="text-slate-400 hover:text-slate-600 text-xs font-semibold"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Grid: Training Hyperparameters vs Results & XAI */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Model Training Form & Experiments (4 cols) */}
        <div className="lg:col-span-4 space-y-5">
          {/* Hyperparameter Config Card */}
          <div className="gh-card p-5 space-y-4">
            <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-slate-500" />
              Train Gradient Boosted Machine
            </h2>

            <form onSubmit={handleTrainModel} className="space-y-3.5">
              <div>
                <label className="text-[11px] font-semibold text-slate-700">Experiment Identifier</label>
                <input
                  type="text"
                  value={expName}
                  onChange={(e) => setExpName(e.target.value)}
                  className="gh-input text-xs mt-1"
                  required
                />
              </div>

              <div>
                <label className="text-[11px] font-semibold text-slate-700">Clinical Benchmark Dataset</label>
                <select
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value as any)}
                  className="gh-input text-xs mt-1 font-medium"
                >
                  <option value="clinical_triage">Acute Emergency Triage Cohort (N = 1,000)</option>
                  <option value="heart_disease">Cleveland Cardiovascular Risk Benchmark (N = 303)</option>
                </select>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex justify-between items-center">
                    <label className="text-[11px] font-semibold text-slate-700">Estimators</label>
                    <span className="font-mono text-[10px] text-slate-500">{nEstimators}</span>
                  </div>
                  <input
                    type="range"
                    min={40}
                    max={250}
                    step={10}
                    value={nEstimators}
                    onChange={(e) => setNEstimators(Number(e.target.value))}
                    className="w-full mt-1.5 accent-indigo-600"
                  />
                </div>

                <div>
                  <div className="flex justify-between items-center">
                    <label className="text-[11px] font-semibold text-slate-700">Learning Rate</label>
                    <span className="font-mono text-[10px] text-slate-500">{learningRate}</span>
                  </div>
                  <input
                    type="range"
                    min={0.01}
                    max={0.25}
                    step={0.01}
                    value={learningRate}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    className="w-full mt-1.5 accent-indigo-600"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <div className="flex justify-between items-center">
                    <label className="text-[11px] font-semibold text-slate-700">Max Depth</label>
                    <span className="font-mono text-[10px] text-slate-500">{maxDepth}</span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={7}
                    step={1}
                    value={maxDepth}
                    onChange={(e) => setMaxDepth(Number(e.target.value))}
                    className="w-full mt-1.5 accent-indigo-600"
                  />
                </div>

                <div>
                  <div className="flex justify-between items-center">
                    <label className="text-[11px] font-semibold text-slate-700">Subsample</label>
                    <span className="font-mono text-[10px] text-slate-500">{subsample}</span>
                  </div>
                  <input
                    type="range"
                    min={0.6}
                    max={1.0}
                    step={0.05}
                    value={subsample}
                    onChange={(e) => setSubsample(Number(e.target.value))}
                    className="w-full mt-1.5 accent-indigo-600"
                  />
                </div>
              </div>

              {/* Optimization toggle */}
              <div className="p-3 bg-indigo-50/50 rounded-xl border border-indigo-100 flex items-center justify-between">
                <div>
                  <p className="text-xs font-semibold text-indigo-900">Before-vs-After Optimization</p>
                  <p className="text-[11px] text-indigo-600/80">Cross-validated grid search tuning</p>
                </div>
                <input
                  type="checkbox"
                  checked={optimizeHyperparams}
                  onChange={(e) => setOptimizeHyperparams(e.target.checked)}
                  className="w-4 h-4 rounded text-indigo-600 accent-indigo-600 cursor-pointer"
                />
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full gh-btn-primary text-xs flex items-center justify-center gap-2 py-2.5"
              >
                <Play className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                {loading ? 'Training & Computing SHAP...' : 'Train & Optimize GBM Model'}
              </button>
            </form>
          </div>

          {/* Past Experiments List */}
          <div className="gh-card p-4 space-y-3">
            <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center justify-between">
              <span>Past Experiments ({experiments.length})</span>
              <Layers className="w-3.5 h-3.5 text-slate-400" />
            </h3>

            <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
              {experiments.map((exp) => (
                <button
                  key={exp.id}
                  onClick={() => handleSelectExp(exp.id)}
                  className={`w-full text-left p-3 rounded-xl border transition-all ${
                    selectedExpId === exp.id
                      ? 'bg-indigo-50 border-indigo-400 text-slate-900 shadow-xs'
                      : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <p className="text-xs font-bold">{exp.name}</p>
                    <span className="text-[10px] font-mono font-bold bg-white px-1.5 py-0.5 rounded border border-indigo-200 text-indigo-700">
                      AUC {exp.tuned_metrics?.auroc || exp.baseline_metrics?.auroc}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 mt-1.5 text-[10px] text-slate-400">
                    <span>{exp.dataset_name}</span>
                    <span>•</span>
                    <span>{exp.sample_count} samples</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right Column: Model Evaluation & XAI Visualizers (8 cols) */}
        <div className="lg:col-span-8 space-y-5">
          {experiment ? (
            <>
              {/* Before-vs-After Comparison Metrics */}
              <div className="gh-card p-5 space-y-4">
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <div>
                    <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded border border-indigo-200">
                      MODEL EVALUATION BENCHMARK
                    </span>
                    <h2 className="text-base font-bold text-slate-900 mt-1">
                      {experiment.name} — Before vs After Optimization
                    </h2>
                    <p className="text-xs text-slate-500">
                      Evaluated on holdout test partition (20% stratified) on {experiment.dataset_name}.
                    </p>
                  </div>

                  <div className="text-right">
                    <span className="text-xs text-slate-400">Status</span>
                    <div className="flex items-center gap-1 text-xs font-bold text-emerald-600">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      COMPLETED
                    </div>
                  </div>
                </div>

                {/* Side-by-Side Metric Cards */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  {/* AUROC */}
                  <div className="p-3.5 rounded-xl border border-indigo-200 bg-indigo-50/30 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold text-slate-500">AUROC</span>
                      <span className="text-[10px] font-bold text-indigo-700 bg-indigo-100 px-1.5 py-0.5 rounded flex items-center">
                        <TrendingUp className="w-3 h-3 mr-0.5" />
                        +{experiment.metrics_delta?.auroc_delta_pct}%
                      </span>
                    </div>
                    <div className="flex items-baseline gap-2">
                      <span className="text-lg font-bold text-slate-900">
                        {experiment.tuned_metrics?.auroc?.toFixed(4)}
                      </span>
                      <span className="text-xs text-slate-400 line-through">
                        {experiment.baseline_metrics?.auroc?.toFixed(4)}
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-400">Baseline vs Tuned</p>
                  </div>

                  {/* F1-Score */}
                  <div className="p-3.5 rounded-xl border border-slate-200 bg-slate-50/50 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold text-slate-500">F1-Score</span>
                      <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-1.5 py-0.5 rounded">
                        +{experiment.metrics_delta?.f1_delta_pct}%
                      </span>
                    </div>
                    <div className="flex items-baseline gap-2">
                      <span className="text-lg font-bold text-slate-900">
                        {experiment.tuned_metrics?.f1_score?.toFixed(4)}
                      </span>
                      <span className="text-xs text-slate-400 line-through">
                        {experiment.baseline_metrics?.f1_score?.toFixed(4)}
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-400">Harmonic Acuity Balance</p>
                  </div>

                  {/* High-Risk Sensitivity */}
                  <div className="p-3.5 rounded-xl border border-slate-200 bg-slate-50/50 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold text-slate-500">Sensitivity / Recall</span>
                      <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-1.5 py-0.5 rounded">
                        +{experiment.metrics_delta?.recall_delta_pct}%
                      </span>
                    </div>
                    <div className="flex items-baseline gap-2">
                      <span className="text-lg font-bold text-slate-900">
                        {((experiment.tuned_metrics?.recall || 0) * 100).toFixed(1)}%
                      </span>
                      <span className="text-xs text-slate-400 line-through">
                        {((experiment.baseline_metrics?.recall || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-400">Life-Threat Identification</p>
                  </div>

                  {/* Accuracy */}
                  <div className="p-3.5 rounded-xl border border-slate-200 bg-slate-50/50 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold text-slate-500">Accuracy</span>
                      <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-1.5 py-0.5 rounded">
                        +{experiment.metrics_delta?.accuracy_delta_pct}%
                      </span>
                    </div>
                    <div className="flex items-baseline gap-2">
                      <span className="text-lg font-bold text-slate-900">
                        {((experiment.tuned_metrics?.accuracy || 0) * 100).toFixed(1)}%
                      </span>
                      <span className="text-xs text-slate-400 line-through">
                        {((experiment.baseline_metrics?.accuracy || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-400">Overall Concordance</p>
                  </div>
                </div>

                {/* Confusion Matrices (Baseline vs Tuned) */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                  <div className="p-3.5 rounded-xl border border-slate-200 bg-white space-y-2">
                    <div className="flex items-center justify-between">
                      <p className="text-xs font-bold text-slate-700">Baseline Confusion Matrix (Default)</p>
                      <span className="text-[10px] text-slate-400 font-mono">Uncalibrated</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-center text-xs">
                      <div className="p-2 bg-slate-50 rounded border border-slate-100">
                        <span className="text-[10px] text-slate-400 block">True Negative (TN)</span>
                        <span className="font-bold text-slate-800">{experiment.confusion_matrix_baseline?.tn}</span>
                      </div>
                      <div className="p-2 bg-red-50/50 rounded border border-red-100">
                        <span className="text-[10px] text-red-500 block">False Positive (FP)</span>
                        <span className="font-bold text-red-700">{experiment.confusion_matrix_baseline?.fp}</span>
                      </div>
                      <div className="p-2 bg-amber-50/50 rounded border border-amber-100">
                        <span className="text-[10px] text-amber-500 block">False Negative (FN)</span>
                        <span className="font-bold text-amber-700">{experiment.confusion_matrix_baseline?.fn}</span>
                      </div>
                      <div className="p-2 bg-emerald-50/50 rounded border border-emerald-100">
                        <span className="text-[10px] text-emerald-600 block">True Positive (TP)</span>
                        <span className="font-bold text-emerald-800">{experiment.confusion_matrix_baseline?.tp}</span>
                      </div>
                    </div>
                  </div>

                  <div className="p-3.5 rounded-xl border border-indigo-200 bg-indigo-50/20 space-y-2">
                    <div className="flex items-center justify-between">
                      <p className="text-xs font-bold text-indigo-900">Tuned Confusion Matrix (Optimized)</p>
                      <span className="text-[10px] font-bold text-indigo-700 font-mono">Reduced FN</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-center text-xs">
                      <div className="p-2 bg-white rounded border border-slate-200">
                        <span className="text-[10px] text-slate-400 block">True Negative (TN)</span>
                        <span className="font-bold text-slate-800">{experiment.confusion_matrix_tuned?.tn}</span>
                      </div>
                      <div className="p-2 bg-white rounded border border-slate-200">
                        <span className="text-[10px] text-slate-400 block">False Positive (FP)</span>
                        <span className="font-bold text-slate-800">{experiment.confusion_matrix_tuned?.fp}</span>
                      </div>
                      <div className="p-2 bg-emerald-50 rounded border border-emerald-200">
                        <span className="text-[10px] text-emerald-600 block font-bold">False Negative (FN)</span>
                        <span className="font-bold text-emerald-800">{experiment.confusion_matrix_tuned?.fn}</span>
                      </div>
                      <div className="p-2 bg-emerald-50 rounded border border-emerald-200">
                        <span className="text-[10px] text-emerald-600 block font-bold">True Positive (TP)</span>
                        <span className="font-bold text-emerald-800">{experiment.confusion_matrix_tuned?.tp}</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Real SHAP Global Feature Importance */}
              <div className="gh-card p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                      <TrendingUp className="w-4 h-4 text-indigo-600" />
                      SHAP Global Feature Importance Rankings
                    </h3>
                    <p className="text-xs text-slate-500">
                      Exact TreeSHAP attributions computed across hold-out test samples.
                    </p>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400">
                    mean(|SHAP value|)
                  </span>
                </div>

                {/* Feature Importance Table & Progress Bars */}
                <div className="space-y-2.5">
                  {(experiment.shap_feature_importance || []).slice(0, 8).map((feat) => (
                    <div key={feat.rank} className="p-2.5 rounded-lg border border-slate-100 bg-slate-50/50 flex flex-col md:flex-row items-start md:items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2.5 w-full md:w-56">
                        <span className="font-mono text-[10px] font-bold bg-white text-slate-700 px-1.5 py-0.5 rounded border border-slate-200">
                          #{feat.rank}
                        </span>
                        <span className="font-bold text-slate-800">{feat.feature}</span>
                      </div>

                      {/* Bar graph visualization */}
                      <div className="flex-1 w-full flex items-center gap-2">
                        <div className="flex-1 bg-slate-200 rounded-full h-2 overflow-hidden">
                          <div
                            className="bg-indigo-600 h-full rounded-full transition-all"
                            style={{ width: `${Math.min(feat.relative_importance_pct * 2.5, 100)}%` }}
                          />
                        </div>
                        <span className="font-mono text-[11px] font-bold text-slate-700 w-12 text-right">
                          {feat.relative_importance_pct}%
                        </span>
                      </div>

                      <div className="text-[11px] text-slate-500 italic w-full md:w-48 text-left md:text-right">
                        {feat.direction}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Real LIME Local Instance Explanations */}
              <div className="gh-card p-5 space-y-4">
                <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-3 border-b border-slate-100 pb-3">
                  <div>
                    <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                      <UserCheck className="w-4 h-4 text-teal-600" />
                      LIME Local Surrogate & Individual Patient Explanations
                    </h3>
                    <p className="text-xs text-slate-500">
                      Instance-level sparse linear models providing transparent clinical rules for decision justification.
                    </p>
                  </div>

                  {/* Patient Profile Selector */}
                  <div className="flex items-center gap-1.5">
                    {(experiment.sample_explanations || []).map((pat, idx) => (
                      <button
                        key={pat.patient_id}
                        type="button"
                        onClick={() => setSelectedPatientIdx(idx)}
                        className={`px-2.5 py-1 rounded-md text-xs font-semibold transition-all ${
                          selectedPatientIdx === idx
                            ? 'bg-teal-600 text-white shadow-xs'
                            : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                        }`}
                      >
                        {pat.patient_id}
                      </button>
                    ))}
                  </div>
                </div>

                {activePatient && (
                  <div className="space-y-4">
                    {/* Active Patient Vitals Card */}
                    <div className="p-3.5 rounded-xl border border-teal-200 bg-teal-50/20 flex flex-col md:flex-row items-start md:items-center justify-between gap-3 text-xs">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-slate-900">{activePatient.patient_id}</span>
                          <span className="font-semibold text-teal-800 bg-teal-100 px-2 py-0.5 rounded-full text-[10px]">
                            {activePatient.clinical_category}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-500 mt-1">
                          True Clinical Outcome: <span className="font-semibold text-slate-700">{activePatient.true_label === 1 ? 'High Risk' : 'Standard Acuity'}</span>
                        </p>
                      </div>

                      <div className="text-right">
                        <span className="text-[10px] text-slate-400 uppercase tracking-wider">GBM Model Risk Score</span>
                        <div className="text-lg font-bold text-teal-900">
                          {(activePatient.predicted_risk_probability * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>

                    {/* Patient physiological values */}
                    <div>
                      <p className="text-[11px] font-bold text-slate-700 uppercase tracking-wider mb-2">
                        Physiological Variables:
                      </p>
                      <div className="grid grid-cols-2 md:grid-cols-5 gap-2 text-xs">
                        {Object.entries(activePatient.patient_features || {}).slice(0, 10).map(([k, v]) => (
                          <div key={k} className="p-2 bg-slate-50 rounded border border-slate-100">
                            <span className="text-[10px] text-slate-400 block capitalize">{k.replace('_', ' ')}</span>
                            <span className="font-mono font-bold text-slate-800">{v}</span>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Local LIME Decision Rules */}
                    <div>
                      <p className="text-[11px] font-bold text-slate-700 uppercase tracking-wider mb-2">
                        Local LIME Threshold Rules (Surrogate Weights):
                      </p>
                      <div className="space-y-2">
                        {(activePatient.lime_rules || []).map((rule, idx) => (
                          <div
                            key={idx}
                            className={`p-2.5 rounded-lg border text-xs flex items-center justify-between ${
                              rule.weight > 0
                                ? 'bg-red-50/50 border-red-200 text-red-900'
                                : 'bg-emerald-50/50 border-emerald-200 text-emerald-900'
                            }`}
                          >
                            <span className="font-mono font-semibold">{rule.rule}</span>
                            <div className="flex items-center gap-2">
                              <span className="font-mono font-bold">
                                {rule.weight > 0 ? `+${rule.weight.toFixed(4)}` : rule.weight.toFixed(4)}
                              </span>
                              <span className={`text-[10px] px-1.5 py-0.5 rounded font-bold ${
                                rule.weight > 0 ? 'bg-red-200 text-red-800' : 'bg-emerald-200 text-emerald-800'
                              }`}>
                                {rule.impact}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="gh-card p-12 text-center text-slate-400 space-y-3">
              <Binary className="w-12 h-12 mx-auto text-slate-300" />
              <p className="text-sm font-semibold text-slate-600">No Experiment Loaded</p>
              <p className="text-xs text-slate-400">
                Configure hyperparameters on the left and click "Train & Optimize GBM Model" to run real training and SHAP/LIME evaluation.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
