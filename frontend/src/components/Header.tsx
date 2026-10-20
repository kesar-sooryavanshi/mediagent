import React from 'react';
import { Bell, Zap, Clock, User, Menu } from 'lucide-react';
import type { IntegrationStatus } from '../types';

interface HeaderProps {
  title?: string;
  pageTitle?: string;
  category?: string;
  pageDescription?: string;
  integrations?: IntegrationStatus | null;
  onToggleMobileMenu?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  title,
  pageTitle,
  category,
  pageDescription,
  integrations,
  onToggleMobileMenu
}) => {
  const displayTitle = title || pageTitle || 'MediAgent';
  const displayDesc = category || pageDescription;

  const isOnline =
    integrations?.llm_provider?.status?.toLowerCase() === 'connected' ||
    integrations?.llm_provider?.status?.toLowerCase() === 'online' ||
    integrations?.database?.status?.toLowerCase() === 'connected' ||
    !integrations; // default true for clean initial display

  return (
    <header className="h-16 bg-white border-b border-slate-200 flex items-center justify-between px-4 md:px-6 sticky top-0 z-20">
      {/* Page info & Hamburger */}
      <div className="flex items-center gap-3">
        {onToggleMobileMenu && (
          <button
            type="button"
            onClick={onToggleMobileMenu}
            className="p-2 rounded-lg hover:bg-slate-100 text-slate-600 hover:text-slate-900 lg:hidden transition-colors"
            title="Open navigation menu"
          >
            <Menu className="w-5 h-5" />
          </button>
        )}

        <div className="flex items-center gap-2">
          <h1 className="text-base md:text-lg font-bold text-slate-900 tracking-tight">{displayTitle}</h1>
          {displayDesc && (
            <span className="hidden sm:inline-block text-[10px] font-mono font-medium px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200">
              {displayDesc}
            </span>
          )}
        </div>
      </div>


      {/* Right-side controls */}
      <div className="flex items-center gap-3">
        {/* System Status Pill */}
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs font-medium">
          <Zap className="w-3.5 h-3.5" />
          <span>{isOnline ? 'All Systems Online' : 'System Degraded'}</span>
        </div>

        {/* Clock */}
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-slate-600 text-xs font-medium">
          <Clock className="w-3.5 h-3.5" />
          <span>{new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}</span>
        </div>

        {/* Notifications */}
        <button className="relative p-2 rounded-lg hover:bg-slate-100 text-slate-500 hover:text-slate-800 transition-colors" title="Notifications">
          <Bell className="w-4.5 h-4.5" />
          <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-red-500"></span>
        </button>

        {/* User avatar */}
        <div className="h-8 w-8 rounded-full bg-gradient-to-tr from-sky-500 to-blue-600 flex items-center justify-center text-white text-xs font-bold shadow-md shadow-sky-500/20 cursor-pointer" title="Admin User">
          <User className="w-4 h-4" />
        </div>
      </div>
    </header>
  );
};
