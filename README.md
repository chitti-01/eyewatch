# EyeWatch – Real-Time Driver Drowsiness Detection System

**EyeWatch** is a full-stack, real-time driver drowsiness detection and monitoring application built with **React + TypeScript + FastAPI + MediaPipe + TensorFlow/Keras**.

The system processes live webcam frames through a decoupled pipeline that separates spatial facial localization, binary eye/mouth CNN classification, and time-based behavioral fatigue tracking:

```text
Webcam Frame (5 FPS)
   └── MediaPipe 468-pt Face Landmarker (Haar cascade fallback)
         ├── Left & Right Eye ROIs  ──► Eye_CNN.keras  (Closed vs Open)
         └── Mouth ROI              ──► Yawn_CNN.keras (no_yawn vs yawn)
               └── Stateful Temporal Drowsiness Tracker
                     └── React Live HUD + Web Audio Alerts
```

---

## Key Features

- **Dual Specialized Binary CNNs**: Replaces a flawed legacy 4-class model with dedicated `Eye_CNN.keras` (`Closed` / `Open`) and `Yawn_CNN.keras` (`no_yawn` / `yawn`) classifiers.
- **468-Point Landmark ROI Extraction**: Uses MediaPipe `FaceLandmarker` (`backend/app/regions.py`) to crop accurate left eye, right eye, and mouth regions, with an OpenCV Haar cascade (`haarcascade_frontalface_alt2.xml`) fallback.
- **Decoupled Temporal State Machine**: Separates per-frame CNN inference from drowsiness decisions—preventing single blinks from triggering false alarms and immediately resetting closure timers to `0.0s` when eyes reopen or the face leaves the frame.
- **Real-Time Dark Dashboard**: React 19 + Vite 8 + TypeScript + Tailwind CSS v4 frontend featuring:
  - Mirrored-safe live canvas HUD bounding boxes with legible labels
  - Real-time Eye State, Yawn State, Fatigue Severity Index, blink counter, and rolling 60s yawn counter
  - Configurable thresholds modal (`GET`/`POST /api/settings`)
  - Single-image CNN tester modal (`POST /api/predict`)
  - Zero-dependency Web Audio API warning chimes and critical alarm tones
- **Robust Failure Handling**: Explicit states for `Searching Face`, `Normal`, `Warning`, `Critical`, backend disconnection, and inference errors—never uses dummy or hardcoded predictions.

---

## System Architecture & Repository Structure

```text
eyewatch/
├── frontend/                          # React 19 + TypeScript + Vite 8 + Tailwind CSS v4
│   ├── src/
│   │   ├── components/
│   │   │   ├── CameraStream.tsx       # Webcam capture loop (5 FPS) & HUD overlay canvas
│   │   │   ├── MetricsCards.tsx       # Eye/Yawn probability breakdowns & session metrics
│   │   │   ├── DrowsinessBanner.tsx   # Normal / Warning / Critical live alert banner
│   │   │   ├── DirectPredictModal.tsx # Single-image CNN testing workbench
│   │   │   ├── SettingsModal.tsx      # Configurable drowsiness threshold controller
│   │   │   └── Navbar.tsx             # Backend health badge, branding & mute toggle
│   │   ├── services/api.ts            # REST client for FastAPI endpoints
│   │   ├── utils/audioAlerts.ts       # Web Audio API warning & critical synthesizers
│   │   ├── types.ts                   # Shared TypeScript interfaces
│   │   └── App.tsx                    # Main dashboard orchestrator
│   ├── package.json
│   └── vite.config.ts                 # Proxies /api to http://127.0.0.1:8000
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app, CORS, lifespan & REST endpoints
│   │   ├── model_loader.py            # Dual-CNN loader, warm-up & legacy fallback
│   │   ├── regions.py                 # MediaPipe 468-pt FaceRegionExtractor
│   │   ├── detector.py                # Multi-ROI detection & CNN inference orchestration
│   │   └── drowsiness_tracker.py      # Stateful time-based drowsiness state machine
│   ├── models/
│   │   ├── Eye_CNN.keras              # Production Eye State CNN (Closed vs Open)
│   │   ├── Yawn_CNN.keras             # Production Yawn Detection CNN (no_yawn vs yawn)
│   │   ├── EyeWatch_Final_Model.keras # Preserved legacy 4-class reference model
│   │   └── face_landmarker.task       # Official MediaPipe FaceLandmarker task bundle
│   ├── training/
│   │   ├── audit_dataset.py           # Dataset statistics, aspect ratio & duplicate audit
│   │   ├── audit_original_model.py    # Legacy 4-class model evaluation & cross-domain check
│   │   ├── make_mouth_crops.py        # Extracts mouth ROIs from YawDD frames via MediaPipe
│   │   └── train_models.py            # Trains & evaluates Eye_CNN and Yawn_CNN
│   ├── audit/                         # Verified evaluation metrics, plots & sample grids
│   │   ├── dataset_stats.json
│   │   ├── mouth_crop_report.json
│   │   ├── original_model_eval.json
│   │   ├── evaluation_results.json
│   │   ├── eye_training_curves.png
│   │   ├── eye_confusion_matrix.png
│   │   ├── yawn_training_curves.png
│   │   ├── yawn_confusion_matrix.png
│   │   ├── original_model_confusion.png
│   │   ├── samples_train.png
│   │   └── samples_test.png
│   ├── tests/
│   │   └── verify_pipeline.py         # End-to-end model, ROI & state-machine test suite
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset Audit & Why Dual Models Replaced the Legacy 4-Class CNN

An audit of the training dataset (`dataset_new`, zero exact duplicates across splits and zero conflicting labels; see [`backend/audit/dataset_stats.json`](backend/audit/dataset_stats.json)) uncovered a critical domain mismatch:

| Class | Train Images | Test Images | Actual Visual Content | Width (min / med / max) | Height (min / med / max) | Median Aspect Ratio |
| :--- | ---: | ---: | :--- | :--- | :--- | ---: |
| `Closed` | 617 | 109 | Cropped single eye | 67 / 300 / 1625 px (test: 77–1280) | 54 / 300 / 1625 px (test: 64–1280) | 1.01 (test: 1.05) |
| `Open` | 617 | 109 | Cropped single eye | 50 / 314 / 1514 px (test: 60–1280) | 40 / 300 / 1515 px (test: 58–1280) | 1.02 (test: 1.05) |
| `no_yawn` | 616 | 109 | **Full in-car YawDD driver cabin frame** | 640 / 640 / 640 px | 480 / 480 / 480 px | 1.33 |
| `yawn` | 617 | 106 | **Full in-car YawDD driver cabin frame** | 640 / 640 / 640 px | 480 / 480 / 480 px | 1.33 |

- **Total raw dataset**: 2,467 training images, 433 test images.
- **Exact duplicate groups / cross-split leakage / conflicting labels**: `0` / `0` / `0`.
- **Root Cause**: Because `no_yawn` and `yawn` were full 640×480 driver scenes rather than mouth crops, the legacy 4-class model achieved `96.30%` test accuracy on the raw split with `100.0%` eye-vs-mouth domain-group accuracy. When cropped mouth ROIs were fed at runtime, the mouth classes received only `~0.2%` probability mass, causing severe misclassifications (`Closed` on open eyes, `yawn` on neutral mouths).
- **Resolution**: `backend/training/make_mouth_crops.py` extracted mouth crops directly from the YawDD frames using the exact same MediaPipe `FaceRegionExtractor` geometry used at inference time ([`backend/audit/mouth_crop_report.json`](backend/audit/mouth_crop_report.json)):

| Split / Class | Source Frames | Extracted Mouth Crops | Failed (`no_face`) | Success Rate |
| :--- | ---: | ---: | ---: | ---: |
| `train/no_yawn` | 616 | 612 | 4 | 99.4% |
| `train/yawn` | 617 | 606 | 11 | 98.2% |
| `test/no_yawn` | 109 | 108 | 1 | 99.1% |
| `test/yawn` | 106 | 103 | 3 | 97.2% |
| **Total** | **1,448** | **1,429** | **19** | **98.7%** |

---

## Model Architecture & Benchmarks

### Dual Binary CNN Architecture (`Eye_CNN.keras` & `Yawn_CNN.keras`)

Both production models share a spatial-preserving convolutional architecture trained on `128 × 128 × 3` RGB inputs:

```text
Input (128 × 128 × 3, RGB [0..255])
  └─ Rescaling(1.0 / 255.0)
  └─ Conv2D(32, 3×3, ReLU)  → MaxPooling2D(2×2)
  └─ Conv2D(64, 3×3, ReLU)  → MaxPooling2D(2×2)
  └─ Conv2D(128, 3×3, ReLU) → MaxPooling2D(2×2)
  └─ Flatten()
  └─ Dense(128, ReLU) → Dropout(0.3)
  └─ Dense(2, Softmax)
```

| Property | Value |
| :--- | :--- |
| Trainable Parameters | `3,304,898` (~12.61 MB weights, ~37.87 MB `.keras` archive with optimizer state) |
| Normalization | Built-in `Rescaling(1.0 / 255.0)` layer |
| Optimizer & Loss | Adam (`lr = 1e-4`), `sparse_categorical_crossentropy` |
| Training Schedule | Batch size `32`, up to `10` epochs, `EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)` |
| `Eye_CNN` Class Order | `0: Closed`, `1: Open` |
| `Yawn_CNN` Class Order | `0: no_yawn`, `1: yawn` |

### Test Set Evaluation Comparison

Metrics verified from [`backend/audit/evaluation_results.json`](backend/audit/evaluation_results.json) and [`backend/audit/original_model_eval.json`](backend/audit/original_model_eval.json):

| Model | Classes | Test Support | Test Accuracy | Per-Class Precision / Recall / F1 | Confusion Matrix |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`Eye_CNN.keras`** (Production) | `Closed` vs `Open` | 218 | **96.79%** | `Closed`: 96.36% / 97.25% / 0.9680<br>`Open`: 97.22% / 96.33% / 0.9677 | `[[106, 3], [4, 105]]` |
| **`Yawn_CNN.keras`** (Production) | `no_yawn` vs `yawn` | 211 | **99.53%** | `no_yawn`: 100.00% / 99.07% / 0.9953<br>`yawn`: 99.04% / 100.00% / 0.9952 | `[[107, 1], [0, 103]]` |
| `EyeWatch_Final_Model.keras` (Legacy 4-class) | `Closed`, `Open`, `no_yawn`, `yawn` | 433 | 96.30%* | Macro Avg: 96.31% / 96.31% / 0.9630 | 4×4 (0 cross-domain errors) |

*\*Legacy 4-class accuracy reflects separation of eye crops vs. full cabin frames (`group_accuracy: 1.0`), not real-world mouth-crop performance.*

### Inference & Runtime Performance Benchmarks

Measured on **CPU-only** (TensorFlow `2.21.0`, Keras `3.15.1`, Python `3.13`, MediaPipe `1.2.3`) via `backend/tests/verify_pipeline.py`:

| Stage / Operation | Measured Latency | Effective Throughput |
| :--- | ---: | ---: |
| `Eye_CNN.keras` single-crop inference | **16.4 – 17.4 ms** | ~57 – 61 inferences/sec |
| `Yawn_CNN.keras` single-crop inference | **15.8 – 16.8 ms** | ~60 – 63 inferences/sec |
| Full frame pipeline (MediaPipe 468-pt landmarks + 2 eye crops + 1 mouth crop) | **~62.0 ms** (steady-state) | ~16 FPS capacity |
| Frontend capture loop (`CameraStream.tsx`) | 200 ms interval (non-overlapping guard) | **5 FPS** target |

### Training Curves & Confusion Matrices

#### Eye State CNN (`Eye_CNN.keras`)

| Training & Validation Curves | Test Confusion Matrix |
| :---: | :---: |
| ![Eye CNN Training Curves](backend/audit/eye_training_curves.png) | ![Eye CNN Confusion Matrix](backend/audit/eye_confusion_matrix.png) |

#### Yawn Detection CNN (`Yawn_CNN.keras`)

| Training & Validation Curves | Test Confusion Matrix |
| :---: | :---: |
| ![Yawn CNN Training Curves](backend/audit/yawn_training_curves.png) | ![Yawn CNN Confusion Matrix](backend/audit/yawn_confusion_matrix.png) |

#### Legacy 4-Class Model (`EyeWatch_Final_Model.keras`)

![Original 4-Class Confusion Matrix](backend/audit/original_model_confusion.png)

---

## Temporal Drowsiness State Machine & Default Thresholds

Defined in [`backend/app/drowsiness_tracker.py`](backend/app/drowsiness_tracker.py), all thresholds are configurable live via the UI Settings modal or `POST /api/settings`:

| Alert Level | Trigger Condition | Drowsiness Score |
| :--- | :--- | :--- |
| **Normal** | Eye closure `< 1.2s` and `< 2` yawns in rolling `60s` window | `15.0` (or `0.0` when no face is detected) |
| **Warning** | Eye closure `>= 1.2s` **OR** `>= 2` yawns in `60s` window **OR** active yawn `>= 1.2s` | Eye: `55.0 – 90.0` · Yawns: `50.0 + 8 × count` · Active yawn: `45.0` |
| **Critical** | Eye closure `>= 2.2s` **OR** `>= 4` yawns in `60s` window | Eye: `100.0` · Repeated yawns: `85.0` |

- **Blink Rejection**: Counted strictly on a `Closed → Open` transition when closure duration satisfies `0.08s <= duration < eye_closed_warning_sec (1.2s)`.
- **Yawn Counting**: A yawn is counted once on completion (`yawn → no_yawn`) if sustained for at least `1.5s`, and tracked within a rolling `60s` window.
- **Immediate Reset**: `consecutive_closed_seconds` resets unconditionally to `0.0` on any `Open` prediction or when `face_detected` is `False`.

---

## Initialization & Setup Guide

### Prerequisites

- **Python** `3.10+` (tested on `3.13`)
- **Node.js** `18+` and **npm**
- **Git**
- A connected **webcam** (for live browser monitoring)

### 1. Clone the Repository

```bash
git clone https://github.com/chitti-01/eyewatch.git
cd eyewatch
```

### 2. Verify Bundled Model Artifacts

All required model files are included under `backend/models/`:

- `backend/models/Eye_CNN.keras` (~37.87 MB)
- `backend/models/Yawn_CNN.keras` (~37.87 MB)
- `backend/models/EyeWatch_Final_Model.keras` (~37.87 MB, legacy reference)
- `backend/models/face_landmarker.task` (~3.58 MB)

If you ever need to re-download the MediaPipe FaceLandmarker bundle manually:

```bash
curl -L -o backend/models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### 3. Initialize & Start the Backend (FastAPI)

**Windows (PowerShell):**

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**macOS / Linux:**

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify the backend is healthy:

- Health endpoint: `http://127.0.0.1:8000/api/health`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 4. Initialize & Start the Frontend (React + Vite)

Open a **second terminal** at the repository root:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, grant camera permissions when prompted, and click **Start Monitoring**. The Vite dev server automatically proxies `/api` requests to `http://127.0.0.1:8000`.

### 5. Verification & Automated Testing

Run the backend pipeline verification suite (model loading, direct inference, landmark ROI detection, and state-machine escalation/reset assertions) and verify the frontend production build:

```bash
# Backend verification (requires dataset paths for static sample tests)
python backend/tests/verify_pipeline.py

# Frontend TypeScript check + production build
npm --prefix frontend run build
```

> **Note**: `verify_pipeline.py` expects the original dataset (`F:\archive\dataset_new`) and derived mouth crop folder (`backend/training/data/mouth`) for its static image tests.

### 6. (Optional) Reproduce Dataset Audit & Retraining

If you have the `dataset_new/` dataset locally (default path `F:\archive\dataset_new`, configurable via `EYEWATCH_DATA` in the audit scripts):

```bash
python backend/training/audit_dataset.py
python backend/training/audit_original_model.py
python backend/training/make_mouth_crops.py
python backend/training/train_models.py
```

---

## API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns backend status, loaded dual-model metadata, input shape, and class names |
| `POST` | `/api/predict` | Single-image inference (`multipart/form-data` field `file`) |
| `POST` | `/api/analyze-frame` | Full live frame pipeline: landmarks → dual CNNs → temporal drowsiness tracker |
| `GET` | `/api/settings` | Fetches current drowsiness tracker thresholds |
| `POST` | `/api/settings` | Updates drowsiness thresholds dynamically |
| `POST` | `/api/reset-session` | Resets session duration, blink count, yawn history, and timers |

### Sample `GET /api/health` Response

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "Dual CNN (Eye_CNN.keras + Yawn_CNN.keras)",
  "model_path": ".../backend/models",
  "input_size": [128, 128, 3],
  "classes": ["Closed", "Open", "no_yawn", "yawn"],
  "error": null,
  "version": "1.0.0"
}
```

### Sample `POST /api/analyze-frame` Response

```json
{
  "status": "success",
  "detection": {
    "face_detected": true,
    "face_box": [295, 112, 199, 237],
    "eye_box": [353, 145, 144, 67],
    "mouth_box": [369, 241, 114, 114],
    "frame_dimensions": { "width": 640, "height": 480 },
    "eye_state": "Open",
    "eye_confidence": 0.965,
    "eye_probabilities": { "Closed": 0.035, "Open": 0.965 },
    "is_closed": false,
    "yawn_state": "no_yawn",
    "yawn_confidence": 0.9862,
    "yawn_probabilities": { "no_yawn": 0.9862, "yawn": 0.0138 },
    "is_yawning": false,
    "latency_ms": 62.0
  },
  "drowsiness": {
    "drowsiness_level": "Normal",
    "status_message": "Normal driver vigilance. Eyes open, driver attentive.",
    "drowsiness_score": 15.0,
    "consecutive_closed_seconds": 0.0,
    "is_eye_closed": false,
    "is_yawning": false,
    "recent_yawns_count": 0,
    "total_yawns": 0,
    "total_blinks": 0,
    "session_duration_seconds": 12.4,
    "disclaimer": "EyeWatch is an AI-assisted driver monitoring research demonstration. It does not medically confirm sleep and cannot guarantee accident prevention."
  }
}
```

---

## Technology Stack

- **Frontend**: React `19.3`, Vite `8.4`, TypeScript, Tailwind CSS `4.3`, Lucide React, Web Audio API
- **Backend**: Python `3.10–3.13`, FastAPI `0.136`, Uvicorn, Pydantic v2
- **Computer Vision & Deep Learning**: TensorFlow `2.21`, Keras `3.15`, MediaPipe `1.2` (`FaceLandmarker`), OpenCV `4.13`, Pillow, NumPy
- **Evaluation & Tooling**: scikit-learn `1.8`, Matplotlib `3.10`

---

## Safety & Medical Disclaimer

> **Disclaimer**: EyeWatch is an AI-assisted driver monitoring research and academic demonstration system developed for Deep Learning coursework. It does **not** medically confirm sleep or fatigue and cannot guarantee driver safety or accident prevention. It is not a certified automotive safety device.
