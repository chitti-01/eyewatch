import type {
  BackendHealth,
  DirectPredictResponse,
  FrameAnalysisResponse,
  DrowsinessSettings,
} from '../types';

const API_BASE = '/api';

export const api = {
  async getHealth(): Promise<BackendHealth> {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) {
      throw new Error(`Health check failed with status: ${res.status}`);
    }
    return res.json();
  },

  async predictSingleImage(file: File | Blob): Promise<DirectPredictResponse> {
    const formData = new FormData();
    formData.append('file', file, 'test.jpg');

    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
      throw new Error(err.detail || `Predict failed with status: ${res.status}`);
    }
    return res.json();
  },

  async analyzeFrame(blob: Blob): Promise<FrameAnalysisResponse> {
    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');

    const res = await fetch(`${API_BASE}/analyze-frame`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Frame analysis failed' }));
      throw new Error(err.detail || `Frame analysis failed with status: ${res.status}`);
    }
    return res.json();
  },

  async getSettings(): Promise<DrowsinessSettings> {
    const res = await fetch(`${API_BASE}/settings`);
    if (!res.ok) {
      throw new Error(`Failed to fetch settings: ${res.status}`);
    }
    return res.json();
  },

  async updateSettings(settings: Partial<DrowsinessSettings>): Promise<{ status: string; settings: DrowsinessSettings }> {
    const res = await fetch(`${API_BASE}/settings`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(settings),
    });
    if (!res.ok) {
      throw new Error(`Failed to update settings: ${res.status}`);
    }
    return res.json();
  },

  async resetSession(): Promise<{ status: string; message: string }> {
    const res = await fetch(`${API_BASE}/reset-session`, {
      method: 'POST',
    });
    if (!res.ok) {
      throw new Error(`Failed to reset session: ${res.status}`);
    }
    return res.json();
  },
};
