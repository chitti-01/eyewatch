import React, { useRef, useEffect, useState, useCallback } from 'react';
import { CameraOff, Video, VideoOff, RefreshCw, AlertCircle, ScanFace } from 'lucide-react';
import type { DetectionResult, DrowsinessLevel } from '../types';

interface CameraStreamProps {
  isMonitoring: boolean;
  onStartMonitoring: () => void;
  onStopMonitoring: () => void;
  onFrameCapture: (blob: Blob) => Promise<void>;
  detection: DetectionResult | null;
  drowsinessLevel: DrowsinessLevel;
  latencyMs: number;
  isInferenceActive: boolean;
}

export const CameraStream: React.FC<CameraStreamProps> = ({
  isMonitoring,
  onStartMonitoring,
  onStopMonitoring,
  onFrameCapture,
  detection,
  drowsinessLevel,
  latencyMs,
  isInferenceActive,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [stream, setStream] = useState<MediaStream | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [isMirrored, setIsMirrored] = useState(true);

  // References to prevent re-triggering useEffect
  const isCapturingRef = useRef<boolean>(false);
  const onFrameCaptureRef = useRef(onFrameCapture);
  onFrameCaptureRef.current = onFrameCapture;

  // Initialize camera
  const startCamera = useCallback(async () => {
    setCameraError(null);
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
        audio: false,
      });
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
        await videoRef.current.play();
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unable to access camera';
      setCameraError(`Camera Error: ${msg}. Please grant webcam permissions in your browser.`);
    }
  }, []);

  // Stop camera
  const stopCamera = useCallback(() => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      setStream(null);
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    isCapturingRef.current = false;
  }, [stream]);

  // Handle monitoring start/stop
  useEffect(() => {
    if (isMonitoring && !stream) {
      startCamera();
    } else if (!isMonitoring && stream) {
      stopCamera();
    }
  }, [isMonitoring, stream, startCamera, stopCamera]);

  // Robust Periodic frame capture loop without dependency-induced teardowns
  useEffect(() => {
    if (!isMonitoring || !stream) return;

    let isSubscribed = true;
    const interval = setInterval(() => {
      if (!isSubscribed) return;
      if (isCapturingRef.current) return;

      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.paused || video.ended) return;

      // Ensure capture canvas matches video dimensions
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement('canvas');
      }
      const canvas = captureCanvasRef.current;
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      if (canvas.width !== vw || canvas.height !== vh) {
        canvas.width = vw;
        canvas.height = vh;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Draw current video frame to hidden canvas
      ctx.drawImage(video, 0, 0, vw, vh);

      // Lock in-flight request
      isCapturingRef.current = true;
      canvas.toBlob(
        async (blob) => {
          try {
            if (blob && isSubscribed) {
              await onFrameCaptureRef.current(blob);
            }
          } catch (err) {
            console.warn('[EyeWatch] Frame capture submission error:', err);
          } finally {
            if (isSubscribed) {
              isCapturingRef.current = false;
            }
          }
        },
        'image/jpeg',
        0.85
      );
    }, 200); // 5 FPS capture rate

    return () => {
      isSubscribed = false;
      isCapturingRef.current = false;
      clearInterval(interval);
    };
  }, [isMonitoring, stream]);

  // Draw overlay bounding boxes on the HUD canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!isMonitoring || !detection || !detection.face_detected) {
      return;
    }

    const { face_box, eye_box, mouth_box, eye_state, yawn_state } = detection;

    const getX = (x: number, w: number) => {
      return isMirrored ? vw - (x + w) : x;
    };

    // 1. Draw Face Box
    if (face_box) {
      const [fx, fy, fw, fh] = face_box;
      const drawX = getX(fx, fw);

      ctx.save();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#06b6d4'; // Cyan
      ctx.fillStyle = 'rgba(6, 182, 212, 0.08)';
      ctx.beginPath();
      ctx.roundRect(drawX, fy, fw, fh, 12);
      ctx.stroke();
      ctx.fill();

      // Label Tag
      ctx.fillStyle = '#06b6d4';
      ctx.fillRect(drawX, Math.max(0, fy - 22), 95, 20);
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 11px system-ui, sans-serif';
      ctx.fillText('DRIVER FACE', drawX + 8, Math.max(0, fy - 22) + 14);
      ctx.restore();
    }

    // 2. Draw Eye Box
    if (eye_box) {
      const [ex, ey, ew, eh] = eye_box;
      const drawX = getX(ex, ew);
      const isClosed = eye_state === 'Closed';

      ctx.save();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = isClosed ? '#ef4444' : '#10b981'; // Red if Closed, Green if Open
      ctx.fillStyle = isClosed ? 'rgba(239, 68, 68, 0.2)' : 'rgba(16, 185, 129, 0.12)';
      ctx.beginPath();
      ctx.roundRect(drawX, ey, ew, eh, 8);
      ctx.stroke();
      ctx.fill();

      // Label
      const text = `EYES: ${eye_state.toUpperCase()}`;
      ctx.fillStyle = isClosed ? '#ef4444' : '#10b981';
      ctx.fillRect(drawX, Math.max(0, ey - 20), 105, 18);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText(text, drawX + 6, Math.max(0, ey - 20) + 13);
      ctx.restore();
    }

    // 3. Draw Mouth Box
    if (mouth_box) {
      const [mx, my, mw, mh] = mouth_box;
      const drawX = getX(mx, mw);
      const isYawning = yawn_state === 'yawn';

      ctx.save();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = isYawning ? '#f97316' : '#6366f1';
      ctx.fillStyle = isYawning ? 'rgba(249, 115, 22, 0.25)' : 'rgba(99, 102, 241, 0.1)';
      ctx.beginPath();
      ctx.roundRect(drawX, my, mw, mh, 8);
      ctx.stroke();
      ctx.fill();

      // Label
      const text = isYawning ? 'MOUTH: YAWN' : 'MOUTH: NORMAL';
      ctx.fillStyle = isYawning ? '#f97316' : '#6366f1';
      ctx.fillRect(drawX, Math.min(vh - 20, my + mh + 2), 110, 18);
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 10px system-ui, sans-serif';
      ctx.fillText(text, drawX + 6, Math.min(vh - 20, my + mh + 2) + 13);
      ctx.restore();
    }
  }, [detection, isMonitoring, isMirrored]);

  return (
    <div className="relative flex flex-col rounded-3xl bg-slate-900/80 border border-slate-800 p-4 lg:p-5 shadow-2xl overflow-hidden backdrop-blur-sm">
      {/* Top Bar inside Camera Card */}
      <div className="flex items-center justify-between pb-3 mb-2 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 text-xs font-semibold text-slate-300">
            <ScanFace className="w-3.5 h-3.5 text-cyan-400" />
            <span>Driver Camera View</span>
          </div>
          {isMonitoring && (
            <span className="flex items-center gap-1 text-[11px] text-emerald-400 font-medium px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />
              Live Stream
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {isMonitoring && (
            <span className="text-[11px] font-mono text-slate-400 bg-slate-950 px-2.5 py-1 rounded-md border border-slate-800">
              Latency: <span className="text-cyan-400">{latencyMs}ms</span>
            </span>
          )}
          <button
            onClick={() => setIsMirrored(!isMirrored)}
            title="Toggle horizontal mirror"
            className={`text-xs px-2.5 py-1 rounded-md border transition ${
              isMirrored
                ? 'bg-slate-800 border-slate-700 text-slate-200'
                : 'bg-slate-950 border-slate-800 text-slate-400'
            }`}
          >
            Mirror {isMirrored ? 'ON' : 'OFF'}
          </button>
        </div>
      </div>

      {/* Video Viewport */}
      <div className="relative aspect-video w-full rounded-2xl bg-slate-950 overflow-hidden border border-slate-800 flex items-center justify-center">
        {/* HTML5 Video Element */}
        <video
          ref={videoRef}
          playsInline
          muted
          autoPlay
          className={`w-full h-full object-fill transition-transform duration-200 ${
            isMirrored ? 'scale-x-[-1]' : 'scale-x-100'
          } ${!isMonitoring ? 'hidden' : 'block'}`}
        />

        {/* Dynamic ROI Overlay Canvas (un-mirrored CSS so HUD text stays normal and legible) */}
        <canvas
          ref={canvasRef}
          className={`absolute inset-0 w-full h-full pointer-events-none ${
            !isMonitoring ? 'hidden' : 'block'
          }`}
        />

        {/* Inactive Standby Screen */}
        {!isMonitoring && (
          <div className="flex flex-col items-center justify-center p-6 text-center text-slate-400 max-w-sm">
            <div className="w-16 h-16 rounded-2xl bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-500 mb-4 shadow-inner">
              <CameraOff className="w-8 h-8" />
            </div>
            <h3 className="text-base font-semibold text-slate-200 mb-1">
              Camera Monitoring Inactive
            </h3>
            <p className="text-xs text-slate-400 mb-5 leading-relaxed">
              Click &quot;Start Monitoring&quot; to initialize your camera feed, begin facial region localization, and start CNN inference.
            </p>
            <button
              onClick={onStartMonitoring}
              className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-sm shadow-lg shadow-cyan-500/25 transition active:scale-95"
            >
              <Video className="w-4 h-4" />
              <span>Start Monitoring</span>
            </button>
          </div>
        )}

        {/* Camera Error Screen */}
        {cameraError && (
          <div className="absolute inset-0 bg-slate-950/95 flex flex-col items-center justify-center p-6 text-center z-20">
            <AlertCircle className="w-10 h-10 text-rose-500 mb-3" />
            <h3 className="text-sm font-bold text-rose-400 mb-1">Camera Permission Blocked</h3>
            <p className="text-xs text-slate-300 max-w-md mb-4">{cameraError}</p>
            <button
              onClick={startCamera}
              className="flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-white transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Permission</span>
            </button>
          </div>
        )}

        {/* Live HUD Floating Tags */}
        {isMonitoring && (
          <div className="absolute top-3 left-3 flex flex-col gap-1.5 z-10 pointer-events-none">
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-950/80 backdrop-blur-md border border-slate-700/60 text-[11px] font-medium text-slate-200">
              <span
                className={`w-2 h-2 rounded-full ${
                  detection?.face_detected ? 'bg-cyan-400 animate-pulse' : 'bg-amber-400'
                }`}
              />
              <span>{detection?.face_detected ? 'FACE LOCKED' : 'SEARCHING FACE...'}</span>
            </div>

            {drowsinessLevel !== 'Normal' && (
              <div
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md backdrop-blur-md border text-[11px] font-bold ${
                  drowsinessLevel === 'Critical'
                    ? 'bg-red-500/30 border-red-500 text-red-200'
                    : 'bg-amber-500/30 border-amber-500 text-amber-200'
                }`}
              >
                <span>LEVEL: {drowsinessLevel.toUpperCase()}</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom Monitoring Controls */}
      <div className="flex items-center justify-between mt-4 pt-2">
        <div className="text-xs">
          {isMonitoring ? (
            isInferenceActive ? (
              <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                Real-time CNN inference active
              </span>
            ) : (
              <span className="flex items-center gap-1.5 text-amber-400 font-medium">
                <span className="w-2 h-2 rounded-full bg-amber-400 animate-ping" />
                Awaiting model inference...
              </span>
            )
          ) : (
            <span className="text-slate-500">Standby mode</span>
          )}
        </div>

        <div className="flex items-center gap-3">
          {isMonitoring ? (
            <button
              onClick={onStopMonitoring}
              className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold text-sm shadow-lg shadow-rose-600/25 transition active:scale-95"
            >
              <VideoOff className="w-4 h-4" />
              <span>Stop Monitoring</span>
            </button>
          ) : (
            <button
              onClick={onStartMonitoring}
              className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-sm shadow-lg shadow-cyan-500/25 transition active:scale-95"
            >
              <Video className="w-4 h-4" />
              <span>Start Monitoring</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
