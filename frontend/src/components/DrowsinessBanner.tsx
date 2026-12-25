import React from 'react';
import { AlertOctagon, AlertTriangle, CheckCircle2 } from 'lucide-react';
import type { DrowsinessLevel } from '../types';

interface DrowsinessBannerProps {
  level: DrowsinessLevel;
  message: string;
  consecutiveClosedSeconds: number;
  recentYawnsCount: number;
}

export const DrowsinessBanner: React.FC<DrowsinessBannerProps> = ({
  level,
  message,
  consecutiveClosedSeconds,
  recentYawnsCount,
}) => {
  if (level === 'Critical') {
    return (
      <div className="w-full mb-6 p-4 rounded-2xl bg-gradient-to-r from-red-950/80 via-rose-900/60 to-red-950/80 border-2 border-red-500 shadow-2xl shadow-red-500/30 animate-pulse text-white flex flex-col md:flex-row items-center justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="p-3 bg-red-600 rounded-xl shadow-lg shadow-red-600/40 animate-bounce">
            <AlertOctagon className="w-7 h-7 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-xs font-black uppercase tracking-widest bg-red-600 text-white">
                CRITICAL ALERT
              </span>
              <span className="text-sm font-bold text-red-200">
                Immediate Hazard Detected
              </span>
            </div>
            <p className="text-base font-semibold text-white mt-1">
              {message}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-right">
            <p className="text-xs text-red-300 uppercase tracking-wider font-semibold">Eye Closure Duration</p>
            <p className="text-xl font-black text-white">{consecutiveClosedSeconds.toFixed(1)}s</p>
          </div>
          <div className="h-8 w-[1px] bg-red-400/40" />
          <div className="text-right">
            <p className="text-xs text-red-300 uppercase tracking-wider font-semibold">Recent Yawns</p>
            <p className="text-xl font-black text-white">{recentYawnsCount}</p>
          </div>
        </div>
      </div>
    );
  }

  if (level === 'Warning') {
    return (
      <div className="w-full mb-6 p-4 rounded-2xl bg-gradient-to-r from-amber-950/70 via-yellow-950/40 to-amber-950/70 border border-amber-500/60 shadow-lg shadow-amber-500/10 text-amber-100 flex flex-col md:flex-row items-center justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="p-2.5 bg-amber-500/20 text-amber-400 rounded-xl border border-amber-500/40">
            <AlertTriangle className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded text-[11px] font-bold uppercase tracking-wider bg-amber-500 text-slate-950">
                WARNING
              </span>
              <span className="text-xs font-semibold text-amber-300">
                Signs of Driver Fatigue
              </span>
            </div>
            <p className="text-sm font-medium text-amber-100 mt-0.5">
              {message}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs">
          <div className="bg-amber-900/30 px-3 py-1.5 rounded-lg border border-amber-500/30 text-amber-200">
            Closure: <span className="font-bold text-white">{consecutiveClosedSeconds.toFixed(1)}s</span>
          </div>
          <div className="bg-amber-900/30 px-3 py-1.5 rounded-lg border border-amber-500/30 text-amber-200">
            Yawns: <span className="font-bold text-white">{recentYawnsCount}</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="w-full mb-6 p-3.5 rounded-2xl bg-slate-900/60 border border-slate-800 text-slate-300 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <div className="p-2 bg-emerald-500/10 text-emerald-400 rounded-xl border border-emerald-500/20">
          <CheckCircle2 className="w-5 h-5" />
        </div>
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
            Normal Status
          </span>
          <p className="text-sm text-slate-300">
            Driver vigilant and responsive. System actively monitoring.
          </p>
        </div>
      </div>
      <div className="text-xs text-slate-400 hidden sm:block">
        Threshold: 1.2s warning / 2.2s critical
      </div>
    </div>
  );
};
