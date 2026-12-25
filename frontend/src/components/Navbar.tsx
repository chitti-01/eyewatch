import React from 'react';
import { Eye, Volume2, VolumeX, Sliders, Upload, Activity } from 'lucide-react';
import type { BackendHealth } from '../types';

interface NavbarProps {
  health: BackendHealth | null;
  isBackendConnected: boolean;
  isMuted: boolean;
  onToggleMute: () => void;
  onOpenSettings: () => void;
  onOpenTester: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  health,
  isBackendConnected,
  isMuted,
  onToggleMute,
  onOpenSettings,
  onOpenTester,
}) => {
  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800 bg-slate-950/85 backdrop-blur-md px-4 lg:px-8 py-3.5 transition-colors">
      <div className="max-w-7xl mx-auto flex items-center justify-between gap-4">
        {/* EyeWatch Branding */}
        <div className="flex items-center gap-3">
          <div className="relative flex items-center justify-center w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-600 via-blue-600 to-indigo-600 shadow-lg shadow-cyan-500/20 text-white font-bold">
            <Eye className="w-5 h-5 text-white animate-pulse" />
            <span className="absolute -top-1 -right-1 flex h-3 w-3">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-cyan-500"></span>
            </span>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-1.5">
                Eye<span className="text-cyan-400">Watch</span>
              </h1>
              <span className="px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                v1.0 CNN
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">
              Real-Time Driver Drowsiness Detection System
            </p>
          </div>
        </div>

        {/* Center: System Status Pill */}
        <div className="hidden md:flex items-center gap-3 px-3.5 py-1.5 rounded-full bg-slate-900 border border-slate-800 text-xs">
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${isBackendConnected ? 'bg-emerald-400 animate-pulse' : 'bg-rose-500'}`} />
            <span className="font-medium text-slate-300">
              {isBackendConnected ? (
                health?.model_loaded ? 'CNN Engine Online' : 'Model Degraded'
              ) : (
                'Backend Disconnected'
              )}
            </span>
          </div>
          <span className="text-slate-600">|</span>
          <div className="text-slate-400 flex items-center gap-1">
            <Activity className="w-3.5 h-3.5 text-cyan-400" />
            <span>128×128 RGB</span>
          </div>
        </div>

        {/* Right Actions */}
        <div className="flex items-center gap-2">
          {/* Direct Predict Test Modal Trigger */}
          <button
            onClick={onOpenTester}
            title="Open Single-Image CNN Tester"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/60 text-xs font-medium text-slate-200 transition"
          >
            <Upload className="w-3.5 h-3.5 text-cyan-400" />
            <span className="hidden sm:inline">Test Image</span>
          </button>

          {/* Drowsiness Settings */}
          <button
            onClick={onOpenSettings}
            title="Configure Drowsiness Thresholds"
            className="p-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/60 text-slate-300 hover:text-white transition"
          >
            <Sliders className="w-4 h-4" />
          </button>

          {/* Sound Mute/Unmute */}
          <button
            onClick={onToggleMute}
            title={isMuted ? 'Unmute Audio Alerts' : 'Mute Audio Alerts'}
            className={`p-2 rounded-lg border transition ${
              isMuted
                ? 'bg-rose-500/10 border-rose-500/30 text-rose-400 hover:bg-rose-500/20'
                : 'bg-slate-900 border-slate-700/60 text-cyan-400 hover:bg-slate-800'
            }`}
          >
            {isMuted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
          </button>
        </div>
      </div>
    </header>
  );
};
