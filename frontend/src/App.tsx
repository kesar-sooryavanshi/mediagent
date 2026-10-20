import React, { useEffect, useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { OverviewPage } from './pages/OverviewPage';
import { ResearchScannerPage } from './pages/ResearchScannerPage';
import { GBMLabPage } from './pages/GBMLabPage';
import { IntakePage } from './pages/IntakePage';
import { AssessmentPage } from './pages/AssessmentPage';
import { EvidencePage } from './pages/EvidencePage';
import { ReportsPage } from './pages/ReportsPage';
import { ReviewPage } from './pages/ReviewPage';
import { ActivityPage } from './pages/ActivityPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { CaseHistoryPage } from './pages/CaseHistoryPage';
import { SettingsPage } from './pages/SettingsPage';

import { api } from './services/api';
import type { IntegrationStatus } from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('overview');
  const [selectedCaseId, setSelectedCaseId] = useState<string | undefined>(undefined);
  const [integrations, setIntegrations] = useState<IntegrationStatus | null>(null);
  const [pendingReviewsCount, setPendingReviewsCount] = useState<number>(0);
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState<boolean>(false);
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState<boolean>(false);

  useEffect(() => {
    loadIntegrationsAndMetrics();
  }, []);

  const loadIntegrationsAndMetrics = async () => {
    try {
      const status = await api.getIntegrations();
      setIntegrations(status);
      const summary = await api.getDashboardSummary();
      setPendingReviewsCount(summary.metrics.cases_awaiting_review || 0);
    } catch (err) {
      console.error('Failed to load header integrations:', err);
    }
  };

  const handleNavigate = (tab: string, caseId?: string) => {
    setActiveTab(tab);
    if (caseId) {
      setSelectedCaseId(caseId);
    }
  };

  const pageMeta: Record<string, { title: string; category: string }> = {
    overview: { title: 'Overview Dashboard', category: 'Analytics' },
    scanner: { title: 'Research Scanner & AI Paper Analysis', category: 'Research Intelligence' },
    gbm_lab: { title: 'GBM + XAI Laboratory', category: 'Explainable AI' },
    intake: { title: 'Patient Intake', category: 'Clinical Workflow' },
    assessment: { title: 'AI Multi-Agent Assessment', category: 'Intelligence' },
    evidence: { title: 'Medical Evidence & RAG', category: 'Knowledge' },
    reports: { title: 'Clinical Reports', category: 'Documentation' },
    review: { title: 'Clinician Review Queue', category: 'Human-in-the-Loop' },
    activity: { title: 'Agent Activity & Audit', category: 'Auditability' },
    evaluation: { title: 'Research & Evaluation Lab', category: 'Benchmarking' },
    history: { title: 'Case History Registry', category: 'Records' },
    settings: { title: 'Settings & Governance', category: 'Administration' },
  };

  const currentMeta = pageMeta[activeTab] || { title: 'GBM Explain', category: 'Healthcare AI' };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex font-sans">
      <Sidebar
        activeTab={activeTab}
        setActiveTab={(t) => handleNavigate(t)}
        pendingReviewsCount={pendingReviewsCount}
        isCollapsed={isSidebarCollapsed}
        setIsCollapsed={setIsSidebarCollapsed}
        isMobileOpen={isMobileMenuOpen}
        setIsMobileOpen={setIsMobileMenuOpen}
      />

      <div
        className={`flex-1 flex flex-col min-h-screen transition-all duration-200 ml-0 ${
          isSidebarCollapsed ? 'lg:ml-16' : 'lg:ml-64'
        }`}
      >
        <Header
          title={currentMeta.title}
          category={currentMeta.category}
          integrations={integrations}
          onToggleMobileMenu={() => setIsMobileMenuOpen(!isMobileMenuOpen)}
        />

        <main className="flex-1 pb-16">
          {activeTab === 'overview' && <OverviewPage onNavigate={handleNavigate} />}
          {activeTab === 'scanner' && (
            <ResearchScannerPage onNavigateToGBMLab={() => handleNavigate('gbm_lab')} />
          )}
          {activeTab === 'gbm_lab' && <GBMLabPage />}
          {activeTab === 'intake' && (
            <IntakePage
              onCaseCreated={(cId) => handleNavigate('assessment', cId)}
            />
          )}
          {activeTab === 'assessment' && (
            <AssessmentPage
              selectedCaseId={selectedCaseId}
              onNavigate={handleNavigate}
            />
          )}
          {activeTab === 'evidence' && <EvidencePage />}
          {activeTab === 'reports' && (
            <ReportsPage
              selectedCaseId={selectedCaseId}
              onNavigate={handleNavigate}
            />
          )}
          {activeTab === 'review' && (
            <ReviewPage
              selectedCaseId={selectedCaseId}
              onNavigate={handleNavigate}
            />
          )}
          {activeTab === 'activity' && <ActivityPage onNavigate={handleNavigate} />}
          {activeTab === 'evaluation' && <EvaluationPage />}
          {activeTab === 'history' && <CaseHistoryPage onNavigate={handleNavigate} />}
          {activeTab === 'settings' && <SettingsPage />}
        </main>
      </div>
    </div>
  );
};

export default App;

