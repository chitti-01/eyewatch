"""
Landmark-based facial region extraction for EyeWatch.

Uses the MediaPipe FaceLandmarker (468-point face mesh) to locate the face, both eyes and the mouth
accurately, replacing the earlier fixed-proportion crops of a Haar face box (which were mis-positioned).

The SAME crop geometry is used to build the Yawn-CNN training crops (training/make_mouth_crops.py)
and at inference time, so training and runtime inputs are consistent.

Dependencies: `pip install mediapipe` (provides the Tasks API) and the landmark model file
`backend/models/face_landmarker.task` (see README for the download URL).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKER_PATH = os.path.join(HERE, "models", "face_landmarker.task")

# --- MediaPipe face-mesh indices (subject's right eye appears on the image's left) ---
RIGHT_EYE = dict(outer=33, inner=133, upper=(159, 158, 160), lower=(145, 153, 144), brow=(70, 63, 105, 66, 107))
LEFT_EYE = dict(outer=263, inner=362, upper=(386, 385, 387), lower=(374, 380, 373), brow=(336, 296, 334, 293, 300))
MOUTH_CORNERS = (61, 291)
MOUTH_TOP, MOUTH_BOTTOM = 0, 17
# Eye aspect ratio landmark sets (p1..p6) per eye, MediaPipe convention.
EAR_RIGHT = (33, 160, 158, 133, 153, 144)
EAR_LEFT = (362, 385, 387, 263, 373, 380)

Box = Tuple[int, int, int, int]  # x, y, w, h in pixels of the ORIGINAL (un-mirrored) frame


@dataclass
class Region:
    box: Box
    crop_bgr: np.ndarray
    inside_fraction: float  # fraction of the ideal box that lies inside the frame


@dataclass
class RegionResult:
    status: str                      # ok | no_face | partial_face | low_light
    faces_detected: int = 0
    luminance: float = 0.0
    face_box: Optional[Box] = None
    eyes: Dict[str, Region] = field(default_factory=dict)   # "left_eye", "right_eye"
    mouth: Optional[Region] = None
    ear: Dict[str, float] = field(default_factory=dict)     # debug only
    message: str = ""


def _pts(lms, idxs, W, H) -> np.ndarray:
    return np.array([[lms[i].x * W, lms[i].y * H] for i in idxs], dtype=np.float32)


def _make_region(img: np.ndarray, cx: float, cy: float, bw: float, bh: float) -> Optional[Region]:
    """Crop a (bw x bh) box centred at (cx, cy); the box is clipped to the frame."""
    H, W = img.shape[:2]
    x0, y0 = cx - bw / 2.0, cy - bh / 2.0
    x1, y1 = x0 + bw, y0 + bh
    cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return None
    inside = ((cx1 - cx0) * (cy1 - cy0)) / max(bw * bh, 1e-6)
    crop = img[int(cy0):int(cy1), int(cx0):int(cx1)]
    return Region(box=(int(cx0), int(cy0), int(cx1 - cx0), int(cy1 - cy0)), crop_bgr=crop, inside_fraction=float(inside))


def eye_region(img: np.ndarray, lms, spec: dict) -> Optional[Region]:
    """Eye + eyebrow crop framed like the training images (eyelid centred, brow visible, ~1.2:1 aspect)."""
    H, W = img.shape[:2]
    outer = _pts(lms, [spec["outer"]], W, H)[0]
    inner = _pts(lms, [spec["inner"]], W, H)[0]
    upper = _pts(lms, spec["upper"], W, H)
    lower = _pts(lms, spec["lower"], W, H)
    brow = _pts(lms, spec["brow"], W, H)
    eye_w = float(np.linalg.norm(outer - inner))
    lid_c = np.concatenate([upper, lower]).mean(axis=0)
    brow_c = brow.mean(axis=0)
    # vertical centre between the lid and the brow, so eyebrow + eyelid are both framed
    cx = (outer[0] + inner[0]) / 2.0
    cy = 0.65 * lid_c[1] + 0.35 * brow_c[1]
    bw = eye_w * 1.9
    bh = bw * 0.85
    return _make_region(img, cx, cy, bw, bh)


def mouth_region(img: np.ndarray, lms) -> Optional[Region]:
    """Square mouth crop (lips + a little chin/philtrum). Square so a wide-open mouth is not cut off."""
    H, W = img.shape[:2]
    corners = _pts(lms, MOUTH_CORNERS, W, H)
    top = _pts(lms, [MOUTH_TOP], W, H)[0]
    bottom = _pts(lms, [MOUTH_BOTTOM], W, H)[0]
    mouth_w = float(np.linalg.norm(corners[0] - corners[1]))
    mouth_h = float(np.linalg.norm(top - bottom))
    cx = float(corners[:, 0].mean())
    cy = float((top[1] + bottom[1]) / 2.0)
    side = max(mouth_w * 1.7, mouth_h * 1.9)
    return _make_region(img, cx, cy, side, side)


def _ear(lms, idxs, W, H) -> float:
    p = _pts(lms, idxs, W, H)
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = 2.0 * np.linalg.norm(p[0] - p[3])
    return float(v / max(h, 1e-6))


class FaceRegionExtractor:
    """Thread-safe wrapper around the MediaPipe FaceLandmarker (IMAGE mode, stateless per frame)."""

    def __init__(self, model_path: str = LANDMARKER_PATH, num_faces: int = 4,
                 min_confidence: float = 0.5, min_inside: float = 0.7, low_light_luma: float = 40.0):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Face landmark model not found: {model_path}. Download face_landmarker.task (see README).")
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._lm = mp_vision.FaceLandmarker.create_from_options(opts)
        self._lock = threading.Lock()
        self.min_inside = min_inside
        self.low_light_luma = low_light_luma

    def close(self):
        self._lm.close()

    def extract(self, bgr: np.ndarray) -> RegionResult:
        H, W = bgr.shape[:2]
        luma = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            res = self._lm.detect(mp_img)
        faces = res.face_landmarks or []
        if not faces:
            if luma < self.low_light_luma:
                return RegionResult("low_light", 0, luma, message="Too dark to detect a face. Improve lighting.")
            return RegionResult("no_face", 0, luma, message="No face detected.")

        # Several faces: use the largest (closest = the driver)
        def area(l):
            xs = [p.x for p in l]; ys = [p.y for p in l]
            return (max(xs) - min(xs)) * (max(ys) - min(ys))
        lms = max(faces, key=area)
        xs = np.array([p.x for p in lms]) * W
        ys = np.array([p.y for p in lms]) * H
        fx0, fy0 = max(0, int(xs.min())), max(0, int(ys.min()))
        fx1, fy1 = min(W, int(xs.max())), min(H, int(ys.max()))
        face_box = (fx0, fy0, max(1, fx1 - fx0), max(1, fy1 - fy0))
        out = RegionResult("ok", len(faces), luma, face_box=face_box)

        out.eyes["right_eye"] = eye_region(bgr, lms, RIGHT_EYE)
        out.eyes["left_eye"] = eye_region(bgr, lms, LEFT_EYE)
        out.mouth = mouth_region(bgr, lms)
        out.ear = {"right": _ear(lms, EAR_RIGHT, W, H), "left": _ear(lms, EAR_LEFT, W, H)}

        # Partially outside the frame -> do not classify truncated regions
        regs = [r for r in list(out.eyes.values()) + [out.mouth] if r is not None]
        out.eyes = {k: v for k, v in out.eyes.items() if v is not None and v.inside_fraction >= self.min_inside}
        if out.mouth is not None and out.mouth.inside_fraction < self.min_inside:
            out.mouth = None
        if not regs or (not out.eyes and out.mouth is None):
            out.status = "partial_face"
            out.message = "Face is partly outside the frame."
        elif not out.eyes or out.mouth is None:
            out.status = "partial_face"
            out.message = "Eyes or mouth are partly outside the frame."
        if len(faces) > 1:
            out.message = (out.message + " " if out.message else "") + f"{len(faces)} faces detected; tracking the largest."
        return out
