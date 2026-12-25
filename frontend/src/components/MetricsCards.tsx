import React from 'react';
import { Eye, Clock, Zap, BarChart3, Coffee, ScanFace } from 'lucide-react';
import type { DetectionResult, DrowsinessState, DrowsinessLevel } from '../types';

interface MetricsCardsProps {
  detection: DetectionResult | null;
  drowsiness: DrowsinessState | null;
  isMonitoring: boolean;
}

export const MetricsCards: React.FC<MetricsCardsProps> = ({
  detection,
  drowsiness,
  isMonitoring,
}) => {
  const isFaceDetected = Boolean(detection?.face_detected);

  const eyeState = isFaceDetected ? (detection?.eye_state || 'Unknown') : 'Searching Face';
  const isEyeClosed = eyeState === 'Closed';
  const eyeConf = isFaceDetected && detection ? Math.round(detection.eye_confidence * 100) : 0;

  const yawnState = isFaceDetected ? (detection?.yawn_state || 'Unknown') : 'Searching Face';
  const isYawning = yawnState === 'yawn';
  const yawnConf = isFaceDetected && detection ? Math.round(detection.yawn_confidence * 100) : 0;

  const level: DrowsinessLevel = drowsiness?.drowsiness_level || 'Normal';
  const score = isFaceDetected ? (drowsiness?.drowsiness_score ?? 15) : 0;
  const closedDuration = drowsiness?.consecutive_closed_seconds ?? 0;
  const recentYawns = drowsiness?.recent_yawns_count ?? 0;
  const totalYawns = drowsiness?.total_yawns ?? 0;
  const totalBlinks = drowsiness?.total_blinks ?? 0;

  const formatSessionTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const sessionDurationStr = drowsiness
    ? formatSessionTime(drowsiness.session_duration_seconds)
    : '00:00';

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
      {/* 1. Overall Drowsiness Score Card */}
      <div className="sm:col-span-2 rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl backdrop-blur-sm">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Zap className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Driver Vigilance & Drowsiness Index
            </h3>
          </div>
          <span
            className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border ${
              !isFaceDetected
                ? 'bg-slate-800/60 border-slate-700 text-slate-400'
                : level === 'Critical'
                ? 'bg-red-500/20 border-red-500/50 text-red-400 animate-pulse'
                : level === 'Warning'
                ? 'bg-amber-500/20 border-amber-500/50 text-amber-300'
                : 'bg-emerald-500/20 border-emerald-500/40 text-emerald-400'
            }`}
          >
            {isFaceDetected ? level : 'AWAITING FACE'}
          </span>
        </div>

        {/* Progress Score Bar */}
        <div className="space-y-2">
          <div className="flex justify-between items-baseline text-xs">
            <span className="text-slate-400">Fatigue Severity Index</span>
            <span className="font-mono font-bold text-white text-base">{score}%</span>
          </div>
          <div className="w-full h-3 rounded-full bg-slate-950 overflow-hidden p-0.5 border border-slate-800 flex">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                !isFaceDetected
                  ? 'bg-slate-700'
                  : level === 'Critical'
                  ? 'bg-gradient-to-r from-amber-500 to-red-500 shadow-lg shadow-red-500/50'
                  : level === 'Warning'
                  ? 'bg-gradient-to-r from-emerald-500 to-amber-500'
                  : 'bg-gradient-to-r from-cyan-500 to-emerald-500'
              }`}
              style={{ width: `${Math.max(3, score)}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px] text-slate-500 font-medium">
            <span>Normal (0-40)</span>
            <span>Warning (40-75)</span>
            <span>Critical (75-100)</span>
          </div>
        </div>
      </div>

      {/* 2. Eye State Card */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl backdrop-blur-sm flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Eye className="w-4 h-4 text-cyan-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Eye State (CNN)
              </h3>
            </div>
            <span className="text-[10px] font-mono text-slate-500">Class 0 & 1</span>
          </div>

          <div className="flex items-center justify-between my-2">
            <div>
              <p className="text-2xl font-black tracking-tight text-white flex items-center gap-2">
                {eyeState}
                {isFaceDetected ? (
                  isEyeClosed ? (
                    <span className="w-2.5 h-2.5 rounded-full bg-rose-500 animate-ping" />
                  ) : (
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" />
                  )
                ) : (
                  <ScanFace className="w-4 h-4 text-amber-400" />
                )}
              </p>
              <p className="text-xs text-slate-400 mt-0.5">
                {isMonitoring ? (
                  isFaceDetected ? (
                    isEyeClosed ? (
                      <span className="text-rose-400 font-medium">
                        Closed for {closedDuration.toFixed(1)}s
                      </span>
                    ) : (
                      <span className="text-emerald-400 font-medium">Driver eyes open</span>
                    )
                  ) : (
                    <span className="text-amber-400 font-medium">Position face in view</span>
                  )
                ) : (
                  'Awaiting stream'
                )}
              </p>
            </div>

            <div className="text-right">
              <p className="text-xl font-bold font-mono text-cyan-400">{eyeConf}%</p>
              <p className="text-[10px] text-slate-400 uppercase font-semibold">Confidence</p>
            </div>
          </div>
        </div>

        {/* Probability Breakdown */}
        <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5">
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>P(Closed):</span>
            <span className="font-mono text-slate-200">
              {isFaceDetected && detection?.eye_probabilities?.Closed != null
                ? (detection.eye_probabilities.Closed * 100).toFixed(1) + '%'
                : '0.0%'}
            </span>
          </div>
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>P(Open):</span>
            <span className="font-mono text-slate-200">
              {isFaceDetected && detection?.eye_probabilities?.Open != null
                ? (detection.eye_probabilities.Open * 100).toFixed(1) + '%'
                : '0.0%'}
            </span>
          </div>
        </div>
      </div>

      {/* 3. Yawn / Mouth State Card */}
      <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl backdrop-blur-sm flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Coffee className="w-4 h-4 text-amber-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Yawn State (CNN)
              </h3>
            </div>
            <span className="text-[10px] font-mono text-slate-500">Class 2 & 3</span>
          </div>

          <div className="flex items-center justify-between my-2">
            <div>
              <p className="text-2xl font-black tracking-tight text-white flex items-center gap-2">
                {isFaceDetected
                  ? yawnState === 'no_yawn'
                    ? 'No Yawn'
                    : yawnState === 'yawn'
                    ? 'Yawning'
                    : 'Unknown'
                  : 'Searching Face'}
                {isFaceDetected && isYawning && (
                  <span className="w-2.5 h-2.5 rounded-full bg-amber-500 animate-ping" />
                )}
              </p>
              <p className="text-xs text-slate-400 mt-0.5">
                {isMonitoring ? (
                  isFaceDetected ? (
                    isYawning ? (
                      <span className="text-amber-400 font-medium">Yawn in progress</span>
                    ) : (
                      <span className="text-slate-400">Mouth neutral</span>
                    )
                  ) : (
                    <span className="text-amber-400 font-medium">Position face in view</span>
                  )
                ) : (
                  'Awaiting stream'
                )}
              </p>
            </div>

            <div className="text-right">
              <p className="text-xl font-bold font-mono text-amber-400">{yawnConf}%</p>
              <p className="text-[10px] text-slate-400 uppercase font-semibold">Confidence</p>
            </div>
          </div>
        </div>

        {/* Probability Breakdown */}
        <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5">
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>P(yawn):</span>
            <span className="font-mono text-slate-200">
              {isFaceDetected && detection?.yawn_probabilities?.yawn != null
                ? (detection.yawn_probabilities.yawn * 100).toFixed(1) + '%'
                : '0.0%'}
            </span>
          </div>
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>P(no_yawn):</span>
            <span className="font-mono text-slate-200">
              {isFaceDetected && detection?.yawn_probabilities?.no_yawn != null
                ? (detection.yawn_probabilities.no_yawn * 100).toFixed(1) + '%'
                : '0.0%'}
            </span>
          </div>
        </div>
      </div>

      {/* 4. Session Statistics Card */}
      <div className="sm:col-span-2 rounded-2xl bg-slate-900/80 border border-slate-800 p-5 shadow-xl backdrop-blur-sm">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Monitoring Session Telemetry
            </h3>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Clock className="w-3.5 h-3.5 text-slate-500" />
            <span>Duration:</span>
            <span className="font-mono font-bold text-cyan-400">{sessionDurationStr}</span>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
            <p className="text-[11px] text-slate-400 uppercase font-medium">Consecutive Closed</p>
            <p className="text-lg font-mono font-bold text-white mt-1">
              {closedDuration.toFixed(1)} <span className="text-xs font-normal text-slate-400">sec</span>
            </p>
          </div>

          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
            <p className="text-[11px] text-slate-400 uppercase font-medium">Recent Yawns (60s)</p>
            <p className="text-lg font-mono font-bold text-white mt-1">
              {recentYawns} <span className="text-xs font-normal text-slate-400">events</span>
            </p>
          </div>

          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
            <p className="text-[11px] text-slate-400 uppercase font-medium">Total Session Yawns</p>
            <p className="text-lg font-mono font-bold text-white mt-1">{totalYawns}</p>
          </div>

          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
            <p className="text-[11px] text-slate-400 uppercase font-medium">Blinks Counted</p>
            <p className="text-lg font-mono font-bold text-white mt-1">{totalBlinks}</p>
          </div>
        </div>
      </div>
    </div>
  );
};
