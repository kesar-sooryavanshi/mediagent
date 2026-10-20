import React, { useEffect, useState, useRef } from 'react';
import {
  Scan, FileText, Camera, Upload, CheckCircle2, AlertTriangle, ArrowRight,
  Download, Eye, Trash2, RefreshCw, BookOpen, Layers, Table as TableIcon,
  ChevronLeft, ChevronRight, Sparkles, FileSpreadsheet, Binary
} from 'lucide-react';

import { api } from '../services/api';
import type { ResearchDocument, ResearchAnalysis } from '../types';

interface ResearchScannerPageProps {
  onNavigateToGBMLab?: () => void;
}

export const ResearchScannerPage: React.FC<ResearchScannerPageProps> = ({ onNavigateToGBMLab }) => {
  const [documents, setDocuments] = useState<ResearchDocument[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string>('');
  const [selectedDoc, setSelectedDoc] = useState<ResearchDocument | null>(null);
  const [analysis, setAnalysis] = useState<ResearchAnalysis | null>(null);
  const [activeAnalysisTab, setActiveAnalysisTab] = useState<'objectives' | 'models' | 'equations' | 'gaps' | 'tables' | 'references'>('gaps');

  // Scanner States
  const [scanMode, setScanMode] = useState<'pdf' | 'camera'>('pdf');
  const [pdfFile, setPdfFile] = useState<File | null>(null);
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [capturedPages, setCapturedPages] = useState<{ id: string; blob: Blob; url: string }[]>([]);
  const [cameraScanTitle, setCameraScanTitle] = useState<string>('Clinical GBM Research Document Scan');
  
  // Loading & Feedback
  const [loading, setLoading] = useState<boolean>(false);
  const [exportLoading, setExportLoading] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  
  // Multi-page previewer
  const [previewPage, setPreviewPage] = useState<number>(1);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    loadDocuments();
    return () => {
      stopCamera();
    };
  }, []);

  const loadDocuments = async () => {
    try {
      const docs = await api.getResearchDocuments();
      setDocuments(docs);
      if (docs.length > 0) {
        const docToSelect = docs[0];
        setSelectedDocId(docToSelect.id);
        setSelectedDoc(docToSelect);
        loadAnalysis(docToSelect.id);
      }
    } catch (err: any) {
      console.error('Failed to load documents:', err);
    }
  };

  const loadAnalysis = async (docId: string) => {
    try {
      setLoading(true);
      const res = await api.getResearchAnalysis(docId);
      setAnalysis(res);
      setPreviewPage(1);
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to load paper analysis' });
    } finally {
      setLoading(false);
    }
  };

  const handleSelectDoc = (docId: string) => {
    setSelectedDocId(docId);
    const found = documents.find((d) => d.id === docId);
    setSelectedDoc(found || null);
    loadAnalysis(docId);
  };

  // PDF Upload Handler
  const handlePdfUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pdfFile) return;

    try {
      setLoading(true);
      setStatusMessage(null);
      const newDoc = await api.scanResearchPdf(pdfFile);
      setStatusMessage({ type: 'success', text: `Successfully scanned and analyzed: ${newDoc.title}` });
      setPdfFile(null);
      await loadDocuments();
      handleSelectDoc(newDoc.id);
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'PDF scan failed' });
    } finally {
      setLoading(false);
    }
  };

  // Camera Handlers
  const startCamera = async () => {
    try {
      setCameraActive(true);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err: any) {
      setStatusMessage({
        type: 'error',
        text: 'Camera access denied or unavailable. You can also upload multi-page PDF research papers directly.'
      });
      setCameraActive(false);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  };

  const captureCameraPage = () => {
    if (!videoRef.current || !canvasRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      setCapturedPages((prev) => [
        ...prev,
        { id: `page-${prev.length + 1}-${Date.now()}`, blob, url }
      ]);
    }, 'image/jpeg', 0.9);
  };

  const removeCapturedPage = (index: number) => {
    setCapturedPages((prev) => {
      const pageToRemove = prev[index];
      URL.revokeObjectURL(pageToRemove.url);
      return prev.filter((_, i) => i !== index);
    });
  };

  const handleProcessCameraScan = async () => {
    if (capturedPages.length === 0) return;
    try {
      setLoading(true);
      setStatusMessage(null);
      stopCamera();

      const files = capturedPages.map((p, idx) => {
        return new File([p.blob], `scan_page_${idx + 1}.jpg`, { type: 'image/jpeg' });
      });

      const newDoc = await api.scanCameraPages(cameraScanTitle, files);
      setStatusMessage({ type: 'success', text: `Multi-page camera scan analyzed (${capturedPages.length} pages)` });
      setCapturedPages([]);
      await loadDocuments();
      handleSelectDoc(newDoc.id);
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to process camera pages' });
    } finally {
      setLoading(false);
    }
  };

  // Export handlers
  const handleExportPdf = async () => {
    if (!selectedDoc) return;
    try {
      setExportLoading(true);
      const res = await api.exportPdfReport({ document_id: selectedDoc.id });
      window.open(api.getReportDownloadUrl(res.id), '_blank');
      setStatusMessage({ type: 'success', text: `PDF Report generated successfully (${(res.file_size / 1024).toFixed(1)} KB)` });
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to export PDF' });
    } finally {
      setExportLoading(false);
    }
  };

  const handleExportExcel = async () => {
    if (!selectedDoc) return;
    try {
      setExportLoading(true);
      const res = await api.exportExcelReport({ document_id: selectedDoc.id });
      window.open(api.getReportDownloadUrl(res.id), '_blank');
      setStatusMessage({ type: 'success', text: `Excel Audit generated successfully (${(res.file_size / 1024).toFixed(1)} KB)` });
    } catch (err: any) {
      setStatusMessage({ type: 'error', text: err.message || 'Failed to export Excel' });
    } finally {
      setExportLoading(false);
    }
  };

  const currentPageData = selectedDoc?.page_data?.find((p) => p.page_number === previewPage) || {
    page_number: previewPage,
    text: selectedDoc?.extracted_text?.split('\n\n--- Page Break ---\n\n')[previewPage - 1] || 'No content for this page.',
    word_count: 0,
    equations_count: 0,
    has_tables: false
  };

  return (
    <div className="p-4 md:p-6 max-w-7xl mx-auto space-y-6">
      {/* Hidden canvas for video snapshots */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Header Banner */}
      <div className="gh-card p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-sky-100 text-sky-800 border border-sky-200">
              RESEARCH INTELLIGENCE ENGINE
            </span>
            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold bg-emerald-100 text-emerald-800 border border-emerald-200">
              EVIDENCE VERIFIED
            </span>
          </div>
          <h1 className="text-xl md:text-2xl font-bold text-slate-900 mt-2 flex items-center gap-2">
            <Scan className="w-6 h-6 text-sky-600" />
            Research Scanner & AI Paper Analysis
          </h1>
          <p className="text-xs md:text-sm text-slate-500 mt-1">
            Multi-page research document ingestion with OCR, mathematical equation parsing, and evidence-grounded research gap detection.
          </p>
        </div>

        {/* Quick action buttons */}
        <div className="flex items-center gap-2 flex-wrap">
          <button
            onClick={handleExportPdf}
            disabled={!selectedDoc || exportLoading}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Export PDF
          </button>

          <button
            onClick={handleExportExcel}
            disabled={!selectedDoc || exportLoading}
            className="gh-btn-secondary text-xs flex items-center gap-1.5"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-600" />
            Export Excel
          </button>

          {onNavigateToGBMLab && (
            <button
              onClick={onNavigateToGBMLab}
              className="gh-btn-primary text-xs flex items-center gap-1.5"
            >
              <Binary className="w-3.5 h-3.5" />
              Open GBM Lab
              <ArrowRight className="w-3 h-3" />
            </button>
          )}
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
              <AlertTriangle className="w-4 h-4 text-red-600 shrink-0" />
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

      {/* Main Grid: Upload/Scanner vs Document Viewer & Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Scanner & Ingestion (4 cols on large screen) */}
        <div className="lg:col-span-4 space-y-5">
          {/* Document Ingestion Card */}
          <div className="gh-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <Upload className="w-4 h-4 text-slate-500" />
                Ingest Research Document
              </h2>
              {/* Mode switch */}
              <div className="flex items-center bg-slate-100 p-0.5 rounded-lg text-xs font-medium">
                <button
                  type="button"
                  onClick={() => {
                    setScanMode('pdf');
                    stopCamera();
                  }}
                  className={`px-2.5 py-1 rounded-md transition-all ${
                    scanMode === 'pdf' ? 'bg-white shadow-xs text-slate-900 font-semibold' : 'text-slate-600'
                  }`}
                >
                  PDF Upload
                </button>
                <button
                  type="button"
                  onClick={() => setScanMode('camera')}
                  className={`px-2.5 py-1 rounded-md transition-all ${
                    scanMode === 'camera' ? 'bg-white shadow-xs text-slate-900 font-semibold' : 'text-slate-600'
                  }`}
                >
                  Camera Scan
                </button>
              </div>
            </div>

            {/* Mode 1: PDF Upload Form */}
            {scanMode === 'pdf' && (
              <form onSubmit={handlePdfUpload} className="space-y-3">
                <div className="border-2 border-dashed border-slate-200 rounded-xl p-6 text-center hover:border-sky-400 transition-colors bg-slate-50/50">
                  <FileText className="w-8 h-8 text-slate-400 mx-auto mb-2" />
                  <p className="text-xs font-medium text-slate-700">
                    {pdfFile ? pdfFile.name : 'Choose or drop research paper (.pdf)'}
                  </p>
                  <p className="text-[11px] text-slate-400 mt-1">Multi-page support up to 25MB with embedded OCR</p>
                  <input
                    type="file"
                    accept=".pdf,application/pdf"
                    onChange={(e) => setPdfFile(e.target.files?.[0] || null)}
                    className="mt-3 text-xs text-slate-500 file:mr-2 file:py-1 file:px-3 file:rounded-md file:border-0 file:text-xs file:font-semibold file:bg-sky-50 file:text-sky-700 hover:file:bg-sky-100 cursor-pointer"
                  />
                </div>

                <button
                  type="submit"
                  disabled={!pdfFile || loading}
                  className="w-full gh-btn-primary text-xs flex items-center justify-center gap-2 py-2.5"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                  {loading ? 'Processing & Extracting...' : 'Scan & Analyze Research PDF'}
                </button>
              </form>
            )}

            {/* Mode 2: Multi-Page Camera Scanner */}
            {scanMode === 'camera' && (
              <div className="space-y-3">
                <div>
                  <label className="text-[11px] font-semibold text-slate-700">Document Scan Title</label>
                  <input
                    type="text"
                    value={cameraScanTitle}
                    onChange={(e) => setCameraScanTitle(e.target.value)}
                    className="gh-input text-xs mt-1"
                    placeholder="e.g. Clinical Study Hardcopy Pages"
                  />
                </div>

                {cameraActive ? (
                  <div className="space-y-3">
                    <div className="relative rounded-xl overflow-hidden bg-black aspect-4/3 border border-slate-800">
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="w-full h-full object-cover"
                      />
                      <div className="absolute top-2 left-2 bg-red-600 text-white text-[10px] font-bold px-2 py-0.5 rounded-full flex items-center gap-1 animate-pulse">
                        <span className="w-1.5 h-1.5 rounded-full bg-white" />
                        LIVE CAMERA
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={captureCameraPage}
                        className="flex-1 gh-btn-primary text-xs flex items-center justify-center gap-1.5 py-2"
                      >
                        <Camera className="w-4 h-4" />
                        Snap Page #{capturedPages.length + 1}
                      </button>
                      <button
                        type="button"
                        onClick={stopCamera}
                        className="gh-btn-secondary text-xs py-2 px-3"
                      >
                        Stop
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={startCamera}
                    className="w-full border-2 border-dashed border-sky-200 rounded-xl p-5 text-center hover:border-sky-400 bg-sky-50/50 transition-colors"
                  >
                    <Camera className="w-8 h-8 text-sky-600 mx-auto mb-2" />
                    <p className="text-xs font-semibold text-slate-900">Activate Camera Scanner</p>
                    <p className="text-[11px] text-slate-500 mt-1">Scan research paper pages directly using mobile or webcam</p>
                  </button>
                )}

                {/* Captured pages gallery */}
                {capturedPages.length > 0 && (
                  <div className="space-y-2 pt-2 border-t border-slate-100">
                    <p className="text-[11px] font-semibold text-slate-700">
                      Captured Pages ({capturedPages.length}):
                    </p>
                    <div className="grid grid-cols-3 gap-2">
                      {capturedPages.map((page, idx) => (
                        <div key={page.id} className="relative group border border-slate-200 rounded-lg overflow-hidden bg-white">
                          <img src={page.url} alt={`Page ${idx + 1}`} className="w-full h-16 object-cover" />
                          <span className="absolute bottom-1 left-1 bg-slate-900/80 text-white text-[9px] px-1 rounded font-mono">
                            p.{idx + 1}
                          </span>
                          <button
                            type="button"
                            onClick={() => removeCapturedPage(idx)}
                            className="absolute top-1 right-1 bg-red-600/90 hover:bg-red-700 text-white p-0.5 rounded opacity-0 group-hover:opacity-100 transition-opacity"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={handleProcessCameraScan}
                      disabled={loading}
                      className="w-full gh-btn-primary text-xs flex items-center justify-center gap-2 py-2.5 mt-2"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                      {loading ? 'Processing Multi-Page Scan...' : `Process All ${capturedPages.length} Pages`}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Scanned Paper Registry / History */}
          <div className="gh-card p-4 space-y-3">
            <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center justify-between">
              <span>Scanned Documents ({documents.length})</span>
              <BookOpen className="w-3.5 h-3.5 text-slate-400" />
            </h3>

            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {documents.map((doc) => (
                <button
                  key={doc.id}
                  onClick={() => handleSelectDoc(doc.id)}
                  className={`w-full text-left p-3 rounded-xl border transition-all ${
                    selectedDocId === doc.id
                      ? 'bg-sky-50 border-sky-400 text-slate-900 shadow-xs'
                      : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <p className="text-xs font-bold line-clamp-2">{doc.title}</p>
                  <div className="flex items-center gap-2 mt-1.5 text-[10px] text-slate-400">
                    <span className="bg-slate-100 px-1.5 py-0.5 rounded font-mono text-slate-600">
                      {doc.page_count} pages
                    </span>
                    <span>{doc.file_type.toUpperCase()}</span>
                    <span>•</span>
                    <span>{new Date(doc.created_at).toLocaleDateString()}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right Column: Multi-Page Viewer & AI Report Analysis (8 cols) */}
        <div className="lg:col-span-8 space-y-5">
          {selectedDoc ? (
            <>
              {/* Document Metadata Strip */}
              <div className="gh-card p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-sky-700 bg-sky-50 px-2 py-0.5 rounded border border-sky-200">
                      {selectedDoc.filename}
                    </span>
                    <span className="text-[11px] text-slate-500">
                      {selectedDoc.page_count} Pages ({((selectedDoc.file_size || 0) / 1024).toFixed(0)} KB)
                    </span>
                    {selectedDoc.ocr_applied && (
                      <span className="text-[10px] bg-amber-50 text-amber-700 border border-amber-200 px-1.5 py-0.5 rounded">
                        OCR Enhanced
                      </span>
                    )}
                  </div>
                  <h2 className="text-sm md:text-base font-bold text-slate-900">
                    {selectedDoc.title}
                  </h2>
                </div>

                {/* Page Switcher */}
                <div className="flex items-center gap-1.5 bg-slate-50 p-1 rounded-lg border border-slate-200">
                  <button
                    disabled={previewPage <= 1}
                    onClick={() => setPreviewPage((p) => Math.max(1, p - 1))}
                    className="p-1 rounded hover:bg-white text-slate-600 disabled:opacity-40"
                  >
                    <ChevronLeft className="w-4 h-4" />
                  </button>
                  <span className="text-xs font-mono font-semibold px-2 text-slate-700">
                    Page {previewPage} of {selectedDoc.page_count || 1}
                  </span>
                  <button
                    disabled={previewPage >= (selectedDoc.page_count || 1)}
                    onClick={() => setPreviewPage((p) => Math.min(selectedDoc.page_count || 1, p + 1))}
                    className="p-1 rounded hover:bg-white text-slate-600 disabled:opacity-40"
                  >
                    <ChevronRight className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* Analysis Navigation Tabs */}
              <div className="flex items-center gap-1 border-b border-slate-200 overflow-x-auto pb-1 text-xs">
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('gaps')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'gaps'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5 text-sky-600" />
                  Evidence & Research Gaps
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('equations')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'equations'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <Binary className="w-3.5 h-3.5 text-indigo-600" />
                  Equations & Formulations ({analysis?.equations?.length || 0})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('models')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'models'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <Layers className="w-3.5 h-3.5 text-teal-600" />
                  GBM Models & XAI
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('objectives')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'objectives'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <FileText className="w-3.5 h-3.5 text-slate-500" />
                  Objectives & Methodology
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('tables')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'tables'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <TableIcon className="w-3.5 h-3.5 text-amber-600" />
                  Tables & Figures
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAnalysisTab('references')}
                  className={`px-3 py-2 rounded-t-lg font-semibold flex items-center gap-1.5 transition-all whitespace-nowrap ${
                    activeAnalysisTab === 'references'
                      ? 'border-b-2 border-sky-600 text-sky-700 bg-sky-50/50'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  <BookOpen className="w-3.5 h-3.5 text-purple-600" />
                  References ({analysis?.references?.length || 0})
                </button>
              </div>

              {/* TAB 1: Evidence vs Research Gaps (CRITICAL REQUIREMENT) */}
              {activeAnalysisTab === 'gaps' && (
                <div className="space-y-4">
                  {/* Verified Findings Section */}
                  <div className="gh-card p-5 space-y-3">
                    <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                      <div className="flex items-center gap-2">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                          Verified Findings (Direct Grounded Evidence)
                        </h3>
                      </div>
                      <span className="text-[10px] font-bold bg-emerald-100 text-emerald-800 px-2 py-0.5 rounded-full border border-emerald-200">
                        {analysis?.verified_findings?.length || 0} VERIFIED
                      </span>
                    </div>

                    <div className="space-y-3">
                      {(analysis?.verified_findings || []).map((vf) => (
                        <div key={vf.id} className="p-3.5 rounded-xl border border-emerald-200 bg-emerald-50/30 space-y-2">
                          <div className="flex items-start justify-between gap-2">
                            <p className="text-xs font-bold text-slate-900">{vf.claim}</p>
                            <span className="text-[10px] font-mono font-bold bg-white text-emerald-700 border border-emerald-300 px-1.5 py-0.5 rounded shrink-0">
                              {vf.page_ref}
                            </span>
                          </div>
                          <div className="p-2.5 bg-white rounded-lg border border-emerald-100 text-[11px] text-slate-600 italic">
                            "{vf.evidence_quote}"
                          </div>
                          <p className="text-[10px] text-slate-500 font-medium">
                            Source Citation: <span className="font-semibold text-slate-700">{vf.section_ref}</span>
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* AI-Generated Research Gaps Section */}
                  <div className="gh-card p-5 space-y-3">
                    <div className="flex items-center justify-between border-b border-slate-100 pb-2">
                      <div className="flex items-center gap-2">
                        <Sparkles className="w-4 h-4 text-amber-600" />
                        <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                          Potential Research Gaps (AI-Generated Suggestions)
                        </h3>
                      </div>
                      <span className="text-[10px] font-bold bg-amber-100 text-amber-800 px-2 py-0.5 rounded-full border border-amber-200">
                        PROSPECTIVE HYPOTHESES
                      </span>
                    </div>

                    <div className="space-y-3">
                      {(analysis?.research_gaps || []).map((gap) => (
                        <div key={gap.id} className="p-3.5 rounded-xl border border-amber-200 bg-amber-50/20 space-y-2">
                          <div className="flex items-start justify-between gap-2">
                            <div>
                              <div className="flex items-center gap-2">
                                <span className="text-[9px] font-bold bg-amber-600 text-white px-1.5 py-0.5 rounded">
                                  AI SUGGESTION
                                </span>
                                <span className="text-[10px] text-slate-500 font-mono">
                                  Confidence: {intPct(gap.confidence)}%
                                </span>
                              </div>
                              <p className="text-xs font-bold text-slate-900 mt-1">{gap.gap_title}</p>
                            </div>
                            <span className="text-[10px] font-mono text-slate-500 bg-slate-100 px-1.5 py-0.5 rounded shrink-0">
                              {gap.page_ref}
                            </span>
                          </div>

                          <p className="text-xs text-slate-600">{gap.description}</p>

                          <div className="p-2.5 bg-white rounded-lg border border-amber-100 text-[11px] text-slate-700">
                            <span className="font-semibold text-amber-800">Proposed Experimental Methodology: </span>
                            {gap.proposed_methodology}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 2: Mathematical Equations & Ensembles */}
              {activeAnalysisTab === 'equations' && (
                <div className="space-y-4">
                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Extracted Mathematical Formulations
                    </h3>
                    <p className="text-xs text-slate-500">
                      Axiomatic mathematical formulations extracted from the research paper text with variable breakdowns.
                    </p>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-3">
                      {(analysis?.equations || []).map((eq) => (
                        <div key={eq.id} className="p-4 rounded-xl border border-slate-200 bg-slate-50/50 space-y-2.5">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-xs font-bold bg-indigo-50 text-indigo-700 px-2 py-0.5 rounded border border-indigo-200">
                              {eq.id} — {eq.name}
                            </span>
                            <span className="text-[10px] text-slate-400 font-mono">{eq.page_ref}</span>
                          </div>

                          {/* Equation Block */}
                          <div className="p-3 bg-white rounded-lg border border-slate-200 text-xs font-mono text-slate-900 overflow-x-auto shadow-xs text-center">
                            {eq.latex}
                          </div>

                          <p className="text-xs text-slate-600">{eq.explanation}</p>
                          <div className="text-[11px] text-slate-500 pt-1 border-t border-slate-200/60">
                            <span className="font-semibold text-slate-700">Variables: </span>
                            {eq.variables}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 3: GBM Models & XAI Techniques */}
              {activeAnalysisTab === 'models' && (
                <div className="space-y-4">
                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Evaluated Gradient Boosted Machine Architectures
                    </h3>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {(analysis?.gbm_models || []).map((m, idx) => (
                        <div key={idx} className="p-3.5 rounded-xl border border-slate-200 bg-white space-y-2 shadow-xs">
                          <p className="text-xs font-bold text-slate-900">{m.name}</p>
                          <p className="text-[11px] text-slate-500">{m.description}</p>
                          <div className="text-[10px] bg-slate-50 p-2 rounded border border-slate-100 font-mono text-slate-700">
                            {m.architecture}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Explainable AI (XAI) Attribution Methods
                    </h3>
                    <div className="space-y-3">
                      {(analysis?.xai_techniques || []).map((xai, idx) => (
                        <div key={idx} className="p-3.5 rounded-xl border border-slate-200 bg-slate-50/50 space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{xai.name}</span>
                            <span className="text-[10px] bg-sky-50 text-sky-700 border border-sky-200 px-2 py-0.5 rounded font-medium">
                              {xai.type}
                            </span>
                          </div>
                          <p className="text-xs text-slate-600">{xai.role}</p>
                          {xai.formulation && (
                            <code className="block p-2 bg-white rounded border border-slate-200 text-[11px] text-slate-800 font-mono">
                              {xai.formulation}
                            </code>
                          )}
                          <p className="text-[11px] text-slate-500 italic">
                            Clinical Rationale: {xai.rationale}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 4: Objectives & Methodology */}
              {activeAnalysisTab === 'objectives' && (
                <div className="space-y-4">
                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Research Objectives & Clinical Context
                    </h3>
                    <p className="text-xs md:text-sm text-slate-700 leading-relaxed bg-slate-50 p-3.5 rounded-xl border border-slate-200">
                      {analysis?.objectives}
                    </p>
                  </div>

                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Experimental Methodology Pipeline
                    </h3>
                    <p className="text-xs md:text-sm text-slate-700 leading-relaxed bg-slate-50 p-3.5 rounded-xl border border-slate-200">
                      {analysis?.methodology}
                    </p>
                  </div>

                  {/* Datasets */}
                  <div className="gh-card p-5 space-y-3">
                    <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Evaluated Datasets & Cohorts
                    </h3>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {(analysis?.datasets || []).map((ds, idx) => (
                        <div key={idx} className="p-3.5 rounded-xl border border-slate-200 bg-white space-y-1.5">
                          <p className="text-xs font-bold text-slate-900">{ds.name}</p>
                          <div className="text-[11px] text-slate-600 space-y-0.5">
                            <p><b>Size:</b> {ds.sample_size}</p>
                            <p><b>Features:</b> {ds.feature_count}</p>
                            <p><b>Target:</b> {ds.target}</p>
                            <p><b>Class Distribution:</b> {ds.class_ratio}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 5: Tables & Figures */}
              {activeAnalysisTab === 'tables' && (
                <div className="space-y-4">
                  {(analysis?.tables || []).map((tab, idx) => (
                    <div key={idx} className="gh-card p-5 space-y-3">
                      <div className="flex items-center justify-between">
                        <h4 className="text-xs font-bold text-slate-900">
                          {tab.table_number}: {tab.title}
                        </h4>
                        <span className="text-[10px] text-slate-400 font-mono">{tab.page_ref}</span>
                      </div>

                      <div className="overflow-x-auto border border-slate-200 rounded-xl">
                        <table className="w-full text-xs text-left">
                          <thead className="bg-slate-50 border-b border-slate-200 text-slate-700">
                            <tr>
                              {tab.headers.map((h, hIdx) => (
                                <th key={hIdx} className="p-2.5 font-bold">{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {tab.rows.map((r, rIdx) => (
                              <tr key={rIdx} className="hover:bg-slate-50/50">
                                {r.map((cell, cIdx) => (
                                  <td key={cIdx} className="p-2.5 text-slate-600">{cell}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  ))}

                  {/* Charts */}
                  <div className="gh-card p-5 space-y-3">
                    <h4 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                      Extracted Figures & Diagrams
                    </h4>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {(analysis?.charts || []).map((c, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-200 bg-slate-50 space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{c.chart_number}</span>
                            <span className="text-[10px] text-slate-400 font-mono">{c.page_ref}</span>
                          </div>
                          <p className="text-xs font-semibold text-slate-800">{c.title}</p>
                          <p className="text-[11px] text-slate-500 leading-relaxed">{c.caption}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 6: References */}
              {activeAnalysisTab === 'references' && (
                <div className="gh-card p-5 space-y-3">
                  <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                    Extracted Academic Bibliography & Citations
                  </h3>
                  <div className="space-y-2">
                    {(analysis?.references || []).map((ref) => (
                      <div key={ref.id} className="p-3 rounded-xl border border-slate-200 bg-white text-xs space-y-1">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-slate-400 font-bold">[{ref.citation_num}]</span>
                          <span className="font-semibold text-slate-800">{ref.authors} ({ref.year})</span>
                        </div>
                        <p className="text-slate-900 font-medium pl-6">"{ref.title}"</p>
                        <p className="text-slate-500 text-[11px] pl-6">
                          <i>{ref.venue}</i>
                          {ref.url && (
                            <a
                              href={ref.url}
                              target="_blank"
                              rel="noreferrer"
                              className="text-sky-600 hover:underline ml-2"
                            >
                              [DOI/Link]
                            </a>
                          )}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Document Raw Page Text Inspector */}
              <div className="gh-card p-4 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Eye className="w-3.5 h-3.5 text-slate-400" />
                    Page {previewPage} Extracted Content
                  </span>
                  <span className="text-[11px] text-slate-400 font-mono">
                    {currentPageData.word_count || 0} words
                  </span>
                </div>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 font-mono max-h-48 overflow-y-auto whitespace-pre-wrap leading-relaxed">
                  {currentPageData.text}
                </div>
              </div>
            </>
          ) : (
            <div className="gh-card p-12 text-center text-slate-400 space-y-3">
              <Scan className="w-12 h-12 mx-auto text-slate-300" />
              <p className="text-sm font-semibold text-slate-600">No Document Selected</p>
              <p className="text-xs text-slate-400">
                Upload a research paper or take camera snapshots on the left to extract models, equations, and research gaps.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

function intPct(val?: number): number {
  if (val === undefined || val === null) return 85;
  return Math.round(val * 100);
}
