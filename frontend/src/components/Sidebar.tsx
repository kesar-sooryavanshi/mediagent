import React from 'react';
import {
  LayoutDashboard, UserPlus, Cpu, BookOpen, FileText,
  CheckSquare, Activity, BarChart2, History, Settings,
  ShieldAlert, ChevronLeft, ChevronRight, Scan, Binary, X
} from 'lucide-react';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  pendingReviewsCount?: number;
  isCollapsed: boolean;
  setIsCollapsed: (collapsed: boolean) => void;
  isMobileOpen?: boolean;
  setIsMobileOpen?: (open: boolean) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  setActiveTab,
  pendingReviewsCount = 0,
  isCollapsed,
  setIsCollapsed,
  isMobileOpen = false,
  setIsMobileOpen
}) => {
  const menuItems = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'scanner', label: 'Research Scanner', icon: Scan, badge: 'AI OCR' },
    { id: 'gbm_lab', label: 'GBM + XAI Lab', icon: Binary, badge: 'SHAP' },
    { id: 'intake', label: 'Patient Intake', icon: UserPlus },
    { id: 'assessment', label: 'AI Assessment', icon: Cpu },
    { id: 'evidence', label: 'Medical Evidence', icon: BookOpen },
    { id: 'reports', label: 'Clinical Reports', icon: FileText },
    { id: 'review', label: 'Clinician Review', icon: CheckSquare, badge: pendingReviewsCount > 0 ? pendingReviewsCount : undefined },
    { id: 'activity', label: 'Agent Activity', icon: Activity },
    { id: 'evaluation', label: 'Research & Evaluation', icon: BarChart2 },
    { id: 'history', label: 'Case History', icon: History },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  const handleSelectTab = (tabId: string) => {
    setActiveTab(tabId);
    if (setIsMobileOpen) {
      setIsMobileOpen(false);
    }
  };

  return (
    <>
      {/* Mobile Backdrop Overlay */}
      {isMobileOpen && (
        <div
          onClick={() => setIsMobileOpen && setIsMobileOpen(false)}
          className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs z-40 lg:hidden transition-opacity"
        />
      )}

      <aside
        className={`fixed left-0 top-0 h-screen bg-slate-900 text-slate-100 border-r border-slate-800 flex flex-col z-50 transition-all duration-200 select-none ${
          isMobileOpen ? 'translate-x-0 w-64' : '-translate-x-full lg:translate-x-0'
        } ${isCollapsed ? 'lg:w-16' : 'lg:w-64'}`}
      >

      {/* Brand Header */}
      <div className="h-16 px-4 border-b border-slate-800 flex items-center justify-between">
        <div className="flex items-center gap-3 overflow-hidden">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-sky-500 to-blue-600 flex items-center justify-center text-white font-bold text-base shadow-lg shadow-sky-500/20 shrink-0">
            M
          </div>
          {!isCollapsed && (
            <div className="truncate">
              <div className="flex items-center gap-1.5">
                <span className="font-bold text-sm tracking-tight text-white">MediAgent</span>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-400 border border-sky-500/30">
                  v1.0
                </span>
              </div>
              <p className="text-[11px] text-slate-400 truncate">Healthcare AI Triage</p>
            </div>
          )}
        </div>

        <div className="flex items-center gap-1">
          {/* Mobile close button */}
          <button
            onClick={() => setIsMobileOpen && setIsMobileOpen(false)}
            className="p-1.5 rounded-md hover:bg-slate-800 text-slate-400 hover:text-white transition-colors lg:hidden shrink-0"
            title="Close menu"
          >
            <X className="w-5 h-5" />
          </button>

          {/* Desktop collapse button */}
          <button
            onClick={() => setIsCollapsed(!isCollapsed)}
            title={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden lg:flex p-1.5 rounded-md hover:bg-slate-800 text-slate-400 hover:text-white transition-colors shrink-0"
          >
            {isCollapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Navigation Items */}
      <nav className="flex-1 py-3 px-2 overflow-y-auto space-y-1">
        {menuItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => handleSelectTab(item.id)}
              title={isCollapsed ? item.label : undefined}
              className={`w-full flex items-center rounded-lg text-sm font-medium transition-all duration-150 ${
                isCollapsed ? 'justify-center p-2.5' : 'justify-between px-3.5 py-2.5'
              } ${
                isActive
                  ? 'bg-sky-600 text-white shadow-md shadow-sky-600/25 font-semibold'
                  : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
              }`}
            >
              <div className="flex items-center gap-3">
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                {(!isCollapsed || isMobileOpen) && <span>{item.label}</span>}
              </div>

              {(!isCollapsed || isMobileOpen) && item.badge !== undefined && (
                <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                  item.badge === 'AI OCR' ? 'bg-sky-500/20 text-sky-300 border border-sky-400/30' :
                  item.badge === 'SHAP' ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-400/30' :
                  'bg-amber-500 text-slate-950'
                }`}>
                  {item.badge}
                </span>
              )}

              {isCollapsed && !isMobileOpen && item.badge !== undefined && (
                <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-amber-400" />
              )}
            </button>
          );
        })}
      </nav>


      {/* Clinical Decision Support Verification Footer */}
      <div className="p-3 border-t border-slate-800 bg-slate-950/50">
        {!isCollapsed ? (
          <div className="p-2.5 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-start gap-2">
            <ShieldAlert className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
            <p className="text-[11px] text-sky-200/90 leading-tight">
              <strong>Clinical Decision Support</strong> — Licensed physician verification & sign-off required.
            </p>
          </div>
        ) : (
          <div className="flex justify-center" title="Clinical Decision Support — Licensed physician verification & sign-off required">
            <ShieldAlert className="w-4 h-4 text-sky-400" />
          </div>
        )}
      </div>
    </aside>
    </>
  );
};

