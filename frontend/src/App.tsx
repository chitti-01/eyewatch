import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Navbar } from './components/Navbar';
import { CameraStream } from './components/CameraStream';
import { MetricsCards } from './components/MetricsCards';
import { DrowsinessBanner } from './components/DrowsinessBanner';
import { DirectPredictModal } from './components/DirectPredictModal';
import { SettingsModal } from './components/SettingsModal';
import { soundManager } from './utils/audioAlerts';
import { api } from './services/api';
import type {
  BackendHealth,
  DetectionResult,
  DrowsinessState,
  DrowsinessLevel,
} from './types';
import { ShieldCheck, AlertOctagon, AlertTriangle, Cpu } from 'lucide-react';

export const App: React.FC = () => {
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [isBackendConnected, setIsBackendConnected] = useState<boolean>(false);
  const [isMonitoring, setIsMonitoring] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(false);

  const [detection, setDetection] = useState<DetectionResult | null>(null);
  const [drowsiness, setDrowsiness] = useState<DrowsinessState | null>(null);
  const [latencyMs, setLatencyMs] = useState<number>(0);
  const [lastPredictionTime, setLastPredictionTime] = useState<number>(0);
  const [apiError, setApiError] = useState<string | null>(null);

  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [isTesterOpen, setIsTesterOpen] = useState<boolean>(false);

  const prevLevelRef = useRef<DrowsinessLevel>('Normal');

  // Check backend health periodically
  const checkHealth = useCallback(async () => {
    try {
      const data = await api.getHealth();
      setHealth(data);
      // Strictly set connected ONLY if model is loaded
      setIsBackendConnected(data.status === 'healthy' && data.model_loaded);
      if (apiError && apiError.includes('Backend')) {
        setApiError(null);
      }
    } catch (err: unknown) {
      setIsBackendConnected(false);
      setHealth(null);
    }
  }, [apiError]);

  useEffect(() => {
    checkHealth();
    const timer = setInterval(checkHealth, 4000);
    return () => clearInterval(timer);
  }, [checkHealth]);

  // Handle frame capture from webcam
  const handleFrameCapture = useCallback(async (blob: Blob) => {
    try {
      const startTime = performance.now();
      const res = await api.analyzeFrame(blob);
      const totalLatency = Math.round(performance.now() - startTime);

      setDetection(res.detection);
      setDrowsiness(res.drowsiness);
      setLatencyMs(totalLatency);
      setLastPredictionTime(Date.now());
      setApiError(null); // Clear errors on success

      const currentLevel = res.drowsiness.drowsiness_level;
      const prevLevel = prevLevelRef.current;

      // Audio alerts based on state
      if (currentLevel === 'Critical') {
        soundManager.playCriticalAlarm();
      } else if (currentLevel === 'Warning') {
        soundManager.stopAlarm();
        if (prevLevel !== 'Warning') {
          soundManager.playWarning();
        }
      } else {
        soundManager.stopAlarm();
      }

      prevLevelRef.current = currentLevel;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[EyeWatch UI] Frame processing error:', msg);
      setApiError(msg);
    }
  }, []);

  // Stop sound and reset state when monitoring stops
  useEffect(() => {
    if (!isMonitoring) {
      soundManager.stopAlarm();
      setDetection(null);
      setDrowsiness(null);
      setLatencyMs(0);
      setLastPredictionTime(0);
      prevLevelRef.current = 'Normal';
    }
  }, [isMonitoring]);

  const handleToggleMute = () => {
    const muted = soundManager.toggleMute();
    setIsMuted(muted);
  };

  const currentLevel: DrowsinessLevel = drowsiness?.drowsiness_level || 'Normal';
  const isInferenceActive = isMonitoring && (Date.now() - lastPredictionTime < 2500);

  return (
    <div className="min-h-screen bg-[#070a13] text-slate-100 flex flex-col font-sans selection:bg-cyan-500/30 selection:text-cyan-200">
      {/* Top Navbar */}
      <Navbar
        health={health}
        isBackendConnected={isBackendConnected}
        isMuted={isMuted}
        onToggleMute={handleToggleMute}
        onOpenSettings={() => setIsSettingsOpen(true)}
        onOpenTester={() => setIsTesterOpen(true)}
      />

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-8 py-6 flex flex-col">
        {/* Backend Offline Warning Banner */}
        {!isBackendConnected && (
          <div className="mb-6 p-4 rounded-2xl bg-rose-950/70 border border-rose-500/60 text-rose-200 text-xs sm:text-sm flex items-center justify-between gap-4 shadow-xl shadow-rose-950/40">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-rose-600 rounded-lg text-white">
                <AlertOctagon className="w-5 h-5" />
              </div>
              <div>
                <p className="font-bold text-white">FastAPI Backend Disconnected</p>
                <p className="text-rose-300 text-xs">
                  Ensure the backend is running: <code className="bg-rose-900/60 px-1.5 py-0.5 rounded">python -m uvicorn app.main:app --host 127.0.0.1 --port 8000</code>
                </p>
              </div>
            </div>
            <button
              onClick={checkHealth}
              className="px-3.5 py-1.5 rounded-lg bg-rose-800 hover:bg-rose-700 text-white font-semibold text-xs transition"
            >
              Retry Connection
            </button>
          </div>
        )}

        {/* Active Frame Processing Error Banner */}
        {apiError && isMonitoring && (
          <div className="mb-6 p-4 rounded-2xl bg-amber-950/70 border border-amber-500/60 text-amber-200 text-xs sm:text-sm flex items-center justify-between gap-4 shadow-xl shadow-amber-950/40">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-amber-600 rounded-lg text-slate-950">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <p className="font-bold text-white">Inference Request Error</p>
                <p className="text-amber-300 text-xs">{apiError}</p>
              </div>
            </div>
            <button
              onClick={() => setApiError(null)}
              className="px-3.5 py-1.5 rounded-lg bg-amber-800/80 hover:bg-amber-700 text-white font-semibold text-xs transition"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Real-Time Drowsiness Status Banner */}
        {isMonitoring && (
          <DrowsinessBanner
            level={currentLevel}
            message={drowsiness?.status_message || 'Monitoring active.'}
            consecutiveClosedSeconds={drowsiness?.consecutive_closed_seconds || 0}
            recentYawnsCount={drowsiness?.recent_yawns_count || 0}
          />
        )}

        {/* Main Monitoring Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Camera Stream Card (7 cols) */}
          <div className="lg:col-span-7">
            <CameraStream
              isMonitoring={isMonitoring}
              onStartMonitoring={() => setIsMonitoring(true)}
              onStopMonitoring={() => setIsMonitoring(false)}
              onFrameCapture={handleFrameCapture}
              detection={detection}
              drowsinessLevel={currentLevel}
              latencyMs={latencyMs}
              isInferenceActive={isInferenceActive}
            />
          </div>

          {/* Right: Telemetry & Metrics Cards (5 cols) */}
          <div className="lg:col-span-5">
            <MetricsCards
              detection={detection}
              drowsiness={drowsiness}
              isMonitoring={isMonitoring}
            />
          </div>
        </div>

        {/* Deep Learning Architecture Details Section */}
        <section className="mt-8 rounded-3xl bg-slate-900/50 border border-slate-800/80 p-6 backdrop-blur-sm">
          <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                <Cpu className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-white">EyeWatch Deep Learning Architecture</h3>
                <p className="text-xs text-slate-400">Pre-trained Convolutional Neural Network (CNN) Specification</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="px-2.5 py-1 rounded-md bg-slate-800 border border-slate-700 text-[11px] font-mono text-cyan-300">
                EyeWatch_Final_Model.keras
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <div className="p-4 rounded-2xl bg-slate-950/60 border border-slate-800/60">
              <span className="text-[10px] uppercase font-bold text-slate-400">Model Input Pipeline</span>
              <p className="text-sm font-semibold text-white mt-1">128 × 128 Pixels (RGB)</p>
              <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">
                Images normalized to [0, 1] range (dividing pixel values by 255.0).
              </p>
            </div>

            <div className="p-4 rounded-2xl bg-slate-950/60 border border-slate-800/60">
              <span className="text-[10px] uppercase font-bold text-slate-400">Class Mapping (Exact Order)</span>
              <div className="grid grid-cols-2 gap-1.5 mt-1 text-[11px] font-mono text-slate-300">
                <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">0: Closed</span>
                <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">1: Open</span>
                <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">2: no_yawn</span>
                <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">3: yawn</span>
              </div>
            </div>

            <div className="p-4 rounded-2xl bg-slate-950/60 border border-slate-800/60">
              <span className="text-[10px] uppercase font-bold text-slate-400">Temporal Decision Logic</span>
              <p className="text-sm font-semibold text-white mt-1">Decoupled State Machine</p>
              <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">
                Separates single-frame CNN classification from consecutive time-based closure and repeated yawning tracking.
              </p>
            </div>
          </div>
        </section>

        {/* Safety Disclaimer Footer */}
        <footer className="mt-8 pt-6 pb-4 border-t border-slate-800/80 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-cyan-500 shrink-0" />
            <p className="max-w-2xl text-[11px] leading-relaxed">
              <strong>Notice:</strong> EyeWatch is an AI-assisted research and academic demonstration system. It does not medically confirm sleep or guarantee driver safety.
            </p>
          </div>
          <p className="text-[11px] font-mono text-slate-600 shrink-0">
            EyeWatch Full-Stack • React + Vite + TS + FastAPI
          </p>
        </footer>
      </main>

      {/* Modals */}
      <DirectPredictModal
        isOpen={isTesterOpen}
        onClose={() => setIsTesterOpen(false)}
      />

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        onSessionReset={() => {
          setDrowsiness(null);
          setDetection(null);
        }}
      />
    </div>
  );
};
export default App;
