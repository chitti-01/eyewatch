import React, { useState, useEffect } from 'react';
import { X, Sliders, RefreshCw, Check } from 'lucide-react';
import { api } from '../services/api';
import type { DrowsinessSettings } from '../types';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSessionReset: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  onSessionReset,
}) => {
  const [settings, setSettings] = useState<DrowsinessSettings>({
    eye_closed_warning_sec: 1.2,
    eye_closed_critical_sec: 2.2,
    yawn_min_duration_sec: 1.5,
    yawn_window_sec: 60.0,
    yawn_warning_count: 2,
    yawn_critical_count: 4,
  });

  const [saving, setSaving] = useState(false);
  const [savedSuccess, setSavedSuccess] = useState(false);

  useEffect(() => {
    if (isOpen) {
      api.getSettings().then(setSettings).catch(console.error);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      const res = await api.updateSettings(settings);
      setSettings(res.settings);
      setSavedSuccess(true);
      setTimeout(() => setSavedSuccess(false), 2000);
    } catch (err) {
      console.error('Failed to update settings', err);
    } finally {
      setSaving(false);
    }
  };

  const handleResetSession = async () => {
    try {
      await api.resetSession();
      onSessionReset();
      onClose();
    } catch (err) {
      console.error('Reset failed', err);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-md">
      <div className="relative w-full max-w-lg rounded-3xl bg-slate-900 border border-slate-800 p-6 shadow-2xl overflow-hidden flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="p-2 bg-slate-800 text-cyan-400 rounded-xl border border-slate-700">
              <Sliders className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-white">Detection Thresholds</h2>
              <p className="text-xs text-slate-400">Configure Phase 4 drowsiness classification timing</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content Sliders */}
        <div className="py-5 space-y-5 text-xs">
          {/* Warning Closure Duration */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-slate-300">
              <span className="font-semibold">Eye Closure Warning Threshold:</span>
              <span className="font-mono font-bold text-amber-400">
                {settings.eye_closed_warning_sec}s
              </span>
            </div>
            <input
              type="range"
              min="0.6"
              max="2.5"
              step="0.1"
              value={settings.eye_closed_warning_sec}
              onChange={(e) =>
                setSettings({ ...settings, eye_closed_warning_sec: parseFloat(e.target.value) })
              }
              className="w-full accent-amber-500 cursor-pointer"
            />
            <p className="text-[11px] text-slate-500">
              Duration of continuous eye closure before triggering a Warning alert (typical blink is 0.2s - 0.4s).
            </p>
          </div>

          {/* Critical Closure Duration */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-slate-300">
              <span className="font-semibold">Eye Closure Critical Alarm Threshold:</span>
              <span className="font-mono font-bold text-rose-400">
                {settings.eye_closed_critical_sec}s
              </span>
            </div>
            <input
              type="range"
              min="1.5"
              max="5.0"
              step="0.1"
              value={settings.eye_closed_critical_sec}
              onChange={(e) =>
                setSettings({ ...settings, eye_closed_critical_sec: parseFloat(e.target.value) })
              }
              className="w-full accent-rose-500 cursor-pointer"
            />
            <p className="text-[11px] text-slate-500">
              Duration of continuous eye closure before sounding the Critical loud alarm.
            </p>
          </div>

          {/* Yawn Count Thresholds */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-slate-300">
              <span className="font-semibold">Yawn Warning Count (per 60s):</span>
              <span className="font-mono font-bold text-cyan-400">
                {settings.yawn_warning_count} yawns
              </span>
            </div>
            <input
              type="range"
              min="1"
              max="5"
              step="1"
              value={settings.yawn_warning_count}
              onChange={(e) =>
                setSettings({ ...settings, yawn_warning_count: parseInt(e.target.value, 10) })
              }
              className="w-full accent-cyan-500 cursor-pointer"
            />
          </div>

          {/* Reset Session Option */}
          <div className="pt-3 border-t border-slate-800 flex items-center justify-between">
            <div>
              <p className="text-xs font-semibold text-slate-200">Reset Current Session</p>
              <p className="text-[11px] text-slate-500">Clears blink counts, yawn history, and timers</p>
            </div>
            <button
              onClick={handleResetSession}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {/* Footer */}
        <div className="pt-4 border-t border-slate-800 flex items-center justify-between">
          <div>
            {savedSuccess && (
              <span className="flex items-center gap-1 text-xs text-emerald-400 font-medium">
                <Check className="w-4 h-4" />
                Settings saved!
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-300 transition"
            >
              Cancel
            </button>
            <button
              onClick={handleSave}
              disabled={saving}
              className="px-5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white shadow-lg shadow-cyan-600/20 transition disabled:opacity-50"
            >
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
