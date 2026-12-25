"""
EyeWatch – Real-Time Driver Drowsiness Detection System
FastAPI Backend Application
"""

import os
import cv2
import numpy as np
import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

from .model_loader import get_model, CLASSES, INPUT_SIZE
from .detector import detect_regions_and_classify
from .drowsiness_tracker import get_tracker

# Configure structured logging for EyeWatch
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("eyewatch.backend")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[EyeWatch] Initializing backend and loading CNN model...")
    model = get_model()
    if model.is_loaded:
        logger.info("[EyeWatch] CNN Models loaded successfully (Eye: %s, Yawn: %s)", model.eye_model_path, model.yawn_model_path)
    else:
        logger.error("[EyeWatch] WARNING: Model could not be loaded: %s", model.load_error)
    yield
    logger.info("[EyeWatch] Shutting down backend.")

app = FastAPI(
    title="EyeWatch API",
    description="Real-Time Driver Drowsiness Detection System API with CNN inference and time-based state tracking",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- SCHEMAS -----------------
class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float
    status: str = "success"

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_path: str
    input_size: list
    classes: list
    error: Optional[str] = None
    version: str = "1.0.0"

class SettingsModel(BaseModel):
    eye_closed_warning_sec: Optional[float] = Field(default=None, ge=0.5, le=10.0)
    eye_closed_critical_sec: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    yawn_min_duration_sec: Optional[float] = Field(default=None, ge=0.5, le=10.0)
    yawn_window_sec: Optional[float] = Field(default=None, ge=10.0, le=300.0)
    yawn_warning_count: Optional[int] = Field(default=None, ge=1, le=20)
    yawn_critical_count: Optional[int] = Field(default=None, ge=2, le=30)

# ----------------- ENDPOINTS -----------------

@app.get("/api/health", response_model=HealthResponse)
def health_check():
    """
    Checks backend health, model load status, and configured classes.
    """
    model = get_model()
    return HealthResponse(
        status="healthy" if model.is_loaded else "degraded",
        model_loaded=model.is_loaded,
        model_name="Dual CNN (Eye_CNN.keras + Yawn_CNN.keras)",
        model_path=model.models_dir,
        input_size=list(INPUT_SIZE) + [3],
        classes=CLASSES,
        error=model.load_error,
        version="1.0.0"
    )

@app.post("/api/predict", response_model=PredictResponse)
async def predict_image(file: UploadFile = File(...)):
    """
    Phase 1 Core Endpoint:
    Accepts an uploaded image, resizes to 128x128, converts to RGB,
    normalizes to [0, 1], runs inference using the existing CNN,
    and returns predicted class, confidence, and class probabilities.
    """
    t_start = time.perf_counter()
    model = get_model()
    if not model.is_loaded:
        logger.error("[EyeWatch Predict] Model not loaded: %s", model.load_error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not loaded: {model.load_error}"
        )

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Uploaded file is empty.")
    except Exception as e:
        logger.error("[EyeWatch Predict] Error reading file: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    try:
        result = model.predict_bytes(image_bytes)
        total_lat = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            "[EyeWatch Predict] Image %d bytes -> Class: %s (%.1f%%) in %.1fms",
            len(image_bytes), result["predicted_class"], result["confidence"] * 100, total_lat
        )
    except ValueError as ve:
        logger.error("[EyeWatch Predict] Preprocessing failed: %s", str(ve))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as ex:
        logger.error("[EyeWatch Predict] Inference error: %s", str(ex))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(ex)}"
        )

    return PredictResponse(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        latency_ms=result["latency_ms"],
        status="success"
    )

@app.post("/api/analyze-frame")
async def analyze_frame(file: UploadFile = File(...)):
    """
    Phase 3 & 4 Real-Time Driver Monitoring Endpoint:
    Accepts a camera frame, localizes face, eye, and mouth regions,
    runs the CNN on the cropped regions, and evaluates time-based drowsiness state.
    """
    t_start = time.perf_counter()
    model = get_model()
    if not model.is_loaded:
        logger.error("[EyeWatch Frame] Model not loaded: %s", model.load_error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model is not loaded: {model.load_error}"
        )

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Empty image buffer.")
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Decoded image is None. Unsupported format.")
    except Exception as e:
        logger.error("[EyeWatch Frame] Frame decoding failed: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image frame: {str(e)}"
        )

    h, w = img_bgr.shape[:2]

    # 1. ROI detection and CNN classification
    try:
        detection = detect_regions_and_classify(img_bgr)
    except Exception as ex:
        logger.error("[EyeWatch Frame] Detection/Inference exception: %s", str(ex), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection failure: {str(ex)}"
        )

    # 2. Update time-based drowsiness state tracker
    tracker = get_tracker()
    drowsiness = tracker.update(
        eye_closed=detection["is_closed"],
        mouth_yawn=detection["is_yawning"],
        face_detected=detection["face_detected"],
    )

    total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    detection["latency_ms"] = total_latency_ms

    logger.info(
        "[EyeWatch Frame] %dx%d (size=%d) | Face: %s | Eye: %s (%.1f%%) | Yawn: %s (%.1f%%) | Level: %s | Latency: %.1fms",
        w, h, len(image_bytes),
        "YES" if detection["face_detected"] else "NO",
        detection["eye_state"], detection["eye_confidence"] * 100,
        detection["yawn_state"], detection["yawn_confidence"] * 100,
        drowsiness["drowsiness_level"],
        total_latency_ms
    )

    return {
        "status": "success",
        "detection": detection,
        "drowsiness": drowsiness,
    }

@app.get("/api/settings")
def get_settings():
    return get_tracker().get_settings()

@app.post("/api/settings")
def update_settings(settings: SettingsModel):
    tracker = get_tracker()
    payload = settings.model_dump(exclude_unset=True)
    tracker.update_settings(payload)
    return {
        "status": "success",
        "settings": tracker.get_settings()
    }

@app.post("/api/reset-session")
def reset_session():
    tracker = get_tracker()
    tracker.reset()
    return {"status": "success", "message": "Session reset successfully."}
