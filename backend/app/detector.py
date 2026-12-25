"""
EyeWatch Face, Eye, and Mouth Region Detection & Multi-ROI Inference.
Combines MediaPipe landmark-based facial localization with Eye_CNN and Yawn_CNN.
Falls back to Haar cascades if landmarks are unavailable.
"""

import os
import cv2
import numpy as np
import logging
from typing import Dict, Any, Tuple, Optional
from .model_loader import get_model
from .regions import FaceRegionExtractor

logger = logging.getLogger("eyewatch.detector")

# Global singleton region extractor
_extractor: Optional[FaceRegionExtractor] = None

def get_extractor() -> FaceRegionExtractor:
    global _extractor
    if _extractor is None:
        _extractor = FaceRegionExtractor()
    return _extractor

# Fallback Haar cascades
ALT2_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml")
cascade_alt2 = cv2.CascadeClassifier(ALT2_PATH)

def detect_regions_and_classify(image_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Analyzes an OpenCV BGR image frame:
    1. Uses MediaPipe FaceRegionExtractor to locate face, left/right eye crops, and mouth crop.
    2. Runs Eye_CNN on eye crops -> Closed / Open.
    3. Runs Yawn_CNN on mouth crop -> no_yawn / yawn.
    4. Returns bounding boxes, classification results, and confidence values.
    """
    model = get_model()
    extractor = get_extractor()
    height, width = image_bgr.shape[:2]

    # 1. Landmark extraction
    res = extractor.extract(image_bgr)

    # If no face found by landmarker, try Haar cascade fallback
    if res.status in ("no_face", "low_light") or res.face_box is None:
        logger.info("[EyeWatch Detector] No face detected via landmarks (status=%s). Trying Haar fallback.", res.status)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        min_dim = max(60, int(min(width, height) * 0.15))
        faces = cascade_alt2.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_dim, min_dim))
        
        if len(faces) == 0:
            return {
                "face_detected": False,
                "message": res.message or "No face detected in camera frame. Please align driver face in view.",
                "face_box": None,
                "eye_box": None,
                "mouth_box": None,
                "frame_dimensions": {"width": width, "height": height},
                "eye_state": "Searching Face",
                "eye_confidence": 0.0,
                "eye_probabilities": {"Closed": 0.0, "Open": 0.0},
                "is_closed": False,
                "yawn_state": "Searching Face",
                "yawn_confidence": 0.0,
                "yawn_probabilities": {"no_yawn": 0.0, "yawn": 0.0},
                "is_yawning": False,
                "latency_ms": 0.0,
            }

        largest_face = max(faces, key=lambda b: b[2] * b[3])
        fx, fy, fw, fh = [int(v) for v in largest_face]
        face_box = [fx, fy, fw, fh]

        # Geometry-based fallback crops
        ex = max(0, fx + int(fw * 0.10))
        ey = max(0, fy + int(fh * 0.18))
        ew = min(width - ex, int(fw * 0.80))
        eh = min(height - ey, int(fh * 0.30))
        eye_box = [ex, ey, ew, eh]
        eye_crop = image_bgr[ey:ey+eh, ex:ex+ew]

        mx = max(0, fx + int(fw * 0.20))
        my = max(0, fy + int(fh * 0.60))
        mw = min(width - mx, int(fw * 0.60))
        mh = min(height - my, int(fh * 0.32))
        mouth_box = [mx, my, mw, mh]
        mouth_crop = image_bgr[my:my+mh, mx:mx+mw]

        left_crop = eye_crop
        right_crop = None
    else:
        fx, fy, fw, fh = res.face_box
        face_box = [int(fx), int(fy), int(fw), int(fh)]

        left_crop = res.eyes.get("left_eye").crop_bgr if "left_eye" in res.eyes else None
        right_crop = res.eyes.get("right_eye").crop_bgr if "right_eye" in res.eyes else None

        # Build an enclosing eye_box covering both eyes
        boxes = [res.eyes[k].box for k in res.eyes]
        if boxes:
            min_x = min(b[0] for b in boxes)
            min_y = min(b[1] for b in boxes)
            max_x = max(b[0] + b[2] for b in boxes)
            max_y = max(b[1] + b[3] for b in boxes)
            eye_box = [int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y)]
        else:
            eye_box = [fx + int(fw * 0.15), fy + int(fh * 0.2), int(fw * 0.7), int(fh * 0.25)]

        if res.mouth is not None:
            mouth_box = [int(v) for v in res.mouth.box]
            mouth_crop = res.mouth.crop_bgr
        else:
            mouth_box = [fx + int(fw * 0.2), fy + int(fh * 0.6), int(fw * 0.6), int(fh * 0.3)]
            mouth_crop = image_bgr[mouth_box[1]:mouth_box[1]+mouth_box[3], mouth_box[0]:mouth_box[0]+mouth_box[2]]

    total_latency = 0.0

    # 2. Classify Eyes with Eye_CNN
    eye_probs_list = []
    if left_crop is not None and left_crop.size > 0:
        _, _, p_l, lat_l = model.predict_eye(left_crop)
        total_latency += lat_l
        eye_probs_list.append(p_l)

    if right_crop is not None and right_crop.size > 0:
        _, _, p_r, lat_r = model.predict_eye(right_crop)
        total_latency += lat_r
        eye_probs_list.append(p_r)

    if eye_probs_list:
        avg_closed = float(np.mean([p["Closed"] for p in eye_probs_list]))
        avg_open = float(np.mean([p["Open"] for p in eye_probs_list]))

        if avg_closed >= 0.5:
            eye_state = "Closed"
            eye_confidence = avg_closed
            is_closed = True
        else:
            eye_state = "Open"
            eye_confidence = avg_open
            is_closed = False

        eye_probs = {
            "Closed": round(avg_closed, 4),
            "Open": round(avg_open, 4),
        }
    else:
        eye_state = "Searching Face"
        eye_confidence = 0.0
        eye_probs = {"Closed": 0.0, "Open": 0.0}
        is_closed = False

    # 3. Classify Mouth with Yawn_CNN
    if mouth_crop is not None and mouth_crop.size > 0:
        state_m, conf_m, probs_m, lat_m = model.predict_mouth(mouth_crop)
        total_latency += lat_m
        yawn_state = state_m
        yawn_confidence = conf_m
        mouth_probs = probs_m
        is_yawning = (state_m == "yawn")
    else:
        yawn_state = "Searching Face"
        yawn_confidence = 0.0
        mouth_probs = {"no_yawn": 0.0, "yawn": 0.0}
        is_yawning = False

    logger.info(
        "[EyeWatch Inference] Eye: %s (%.1f%%) | Mouth: %s (%.1f%%) | Latency: %.2fms",
        eye_state, eye_confidence * 100, yawn_state, yawn_confidence * 100, total_latency
    )

    return {
        "face_detected": True,
        "face_box": face_box,
        "eye_box": eye_box,
        "mouth_box": mouth_box,
        "frame_dimensions": {"width": width, "height": height},
        "eye_state": eye_state,
        "eye_confidence": round(float(eye_confidence), 4),
        "eye_probabilities": eye_probs,
        "is_closed": is_closed,
        "yawn_state": yawn_state,
        "yawn_confidence": round(float(yawn_confidence), 4),
        "yawn_probabilities": mouth_probs,
        "is_yawning": is_yawning,
        "latency_ms": round(total_latency, 2),
    }
