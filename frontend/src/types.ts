export interface ClassProbabilities {
  Closed: number;
  Open: number;
  no_yawn: number;
  yawn: number;
}

export interface DirectPredictResponse {
  predicted_class: 'Closed' | 'Open' | 'no_yawn' | 'yawn';
  confidence: number;
  probabilities: ClassProbabilities;
  latency_ms: number;
  status: string;
}

export interface DetectionResult {
  face_detected: boolean;
  message?: string;
  face_box: [number, number, number, number] | null;
  eye_box: [number, number, number, number] | null;
  mouth_box: [number, number, number, number] | null;
  frame_dimensions?: { width: number; height: number };
  eye_state: 'Closed' | 'Open' | 'Unknown';
  eye_confidence: number;
  eye_probabilities: Partial<ClassProbabilities>;
  is_closed: boolean;
  yawn_state: 'yawn' | 'no_yawn' | 'Unknown';
  yawn_confidence: number;
  yawn_probabilities: Partial<ClassProbabilities>;
  is_yawning: boolean;
  latency_ms: number;
}

export type DrowsinessLevel = 'Normal' | 'Warning' | 'Critical';

export interface DrowsinessState {
  drowsiness_level: DrowsinessLevel;
  status_message: string;
  drowsiness_score: number;
  consecutive_closed_seconds: number;
  is_eye_closed: boolean;
  is_yawning: boolean;
  recent_yawns_count: number;
  total_yawns: number;
  total_blinks: number;
  session_duration_seconds: number;
  disclaimer: string;
}

export interface FrameAnalysisResponse {
  status: string;
  detection: DetectionResult;
  drowsiness: DrowsinessState;
}

export interface BackendHealth {
  status: string;
  model_loaded: boolean;
  model_name: string;
  model_path: string;
  input_size: number[];
  classes: string[];
  error?: string | null;
  version: string;
}

export interface DrowsinessSettings {
  eye_closed_warning_sec: number;
  eye_closed_critical_sec: number;
  yawn_min_duration_sec: number;
  yawn_window_sec: number;
  yawn_warning_count: number;
  yawn_critical_count: number;
}
