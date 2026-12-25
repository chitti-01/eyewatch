import React, { useState, useRef } from 'react';
import { X, Upload, CheckCircle2, AlertCircle, Cpu } from 'lucide-react';
import { api } from '../services/api';
import type { DirectPredictResponse } from '../types';

interface DirectPredictModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const DirectPredictModal: React.FC<DirectPredictModalProps> = ({
  isOpen,
  onClose,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<DirectPredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!isOpen) return null;

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictSingleImage(selectedFile);
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Prediction request failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-md">
      <div className="relative w-full max-w-2xl rounded-3xl bg-slate-900 border border-slate-800 p-6 shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="p-2 bg-cyan-500/10 text-cyan-400 rounded-xl border border-cyan-500/20">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-white">Direct CNN Inference Tester</h2>
              <p className="text-xs text-slate-400">Tests raw POST /api/predict endpoint (128×128 RGB)</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="overflow-y-auto py-5 space-y-5">
          {/* File Picker / Drop Zone */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className="border-2 border-dashed border-slate-700 hover:border-cyan-500 rounded-2xl p-6 text-center cursor-pointer transition bg-slate-950/40 flex flex-col items-center justify-center"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={handleFileChange}
            />
            <div className="w-12 h-12 rounded-xl bg-slate-900 flex items-center justify-center text-slate-400 mb-3 border border-slate-800">
              <Upload className="w-6 h-6 text-cyan-400" />
            </div>
            <p className="text-sm font-semibold text-slate-200">
              {selectedFile ? selectedFile.name : 'Choose an image or drag & drop here'}
            </p>
            <p className="text-xs text-slate-500 mt-1">Supports JPG, PNG, WEBP (resized automatically to 128×128)</p>
          </div>

          {/* Image Preview & Run Button */}
          {previewUrl && (
            <div className="flex flex-col sm:flex-row items-center gap-5 p-4 rounded-xl bg-slate-950/70 border border-slate-800">
              <div className="relative w-32 h-32 rounded-lg overflow-hidden bg-slate-900 border border-slate-700 shrink-0 flex items-center justify-center">
                <img src={previewUrl} alt="Preview" className="w-full h-full object-cover" />
                <span className="absolute bottom-1 right-1 text-[9px] font-mono bg-slate-950/80 px-1 rounded text-slate-300">
                  Target: 128×128
                </span>
              </div>
              <div className="flex-1 w-full flex flex-col gap-2">
                <p className="text-xs text-slate-300 font-medium">Ready for classification</p>
                <p className="text-[11px] text-slate-500 leading-relaxed">
                  The model will convert the image to RGB, resize it to 128×128, normalize pixel values by 255, and pass it through the 4-class CNN.
                </p>
                <button
                  onClick={handlePredict}
                  disabled={loading}
                  className="mt-2 w-full sm:w-auto px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-xs shadow-lg shadow-cyan-500/20 transition disabled:opacity-50 flex items-center justify-center gap-2"
                >
                  {loading ? (
                    <span>Running Inference...</span>
                  ) : (
                    <>
                      <Cpu className="w-4 h-4" />
                      <span>Execute /api/predict</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {/* Error Message */}
          {error && (
            <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-500/50 text-rose-200 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}

          {/* Prediction Result Display */}
          {result && (
            <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Predicted Class</span>
                  <p className="text-2xl font-black text-white mt-0.5 flex items-center gap-2">
                    {result.predicted_class}
                    <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                  </p>
                </div>
                <div className="text-right">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Confidence</span>
                  <p className="text-xl font-mono font-bold text-cyan-400 mt-0.5">
                    {(result.confidence * 100).toFixed(2)}%
                  </p>
                </div>
              </div>

              {/* Class Probability Distribution */}
              <div className="space-y-2 pt-2 border-t border-slate-800">
                <p className="text-xs font-semibold text-slate-300">All 4 Output Class Probabilities:</p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  {Object.entries(result.probabilities).map(([cls, prob]) => (
                    <div key={cls} className="p-2.5 rounded-lg bg-slate-900 border border-slate-800/80">
                      <div className="flex justify-between items-center mb-1">
                        <span className={`font-medium ${cls === result.predicted_class ? 'text-cyan-400 font-bold' : 'text-slate-400'}`}>
                          {cls}
                        </span>
                        <span className="font-mono text-slate-300">{(prob * 100).toFixed(2)}%</span>
                      </div>
                      <div className="w-full h-1.5 rounded-full bg-slate-950 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${cls === result.predicted_class ? 'bg-cyan-400' : 'bg-slate-700'}`}
                          style={{ width: `${Math.max(2, prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between text-[11px] text-slate-500 pt-1">
                <span>Inference Latency: {result.latency_ms} ms</span>
                <span>Ordering: [Closed, Open, no_yawn, yawn]</span>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="pt-4 border-t border-slate-800 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 transition"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
