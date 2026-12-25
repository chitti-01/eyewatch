"""
EyeWatch Model Loader and Inference Module.
Loads specialized CNN models for Eye State (Closed vs Open) and Yawn Detection (no_yawn vs yawn).
Maintains backwards compatibility for legacy 4-class inference.
"""

import os
import io
import time
import logging
from typing import Tuple, Dict, Any, Optional
import numpy as np
from PIL import Image
import keras

logger = logging.getLogger("eyewatch.model_loader")

EYE_CLASSES = ["Closed", "Open"]
YAWN_CLASSES = ["no_yawn", "yawn"]
FOUR_CLASSES = ["Closed", "Open", "no_yawn", "yawn"]
INPUT_SIZE = (128, 128)

class EyeWatchModel:
    _instance: Optional["EyeWatchModel"] = None

    def __init__(self):
        self.models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        self.model_path = os.path.join(self.models_dir, "Eye_CNN.keras")
        self.eye_model_path = os.path.join(self.models_dir, "Eye_CNN.keras")
        self.yawn_model_path = os.path.join(self.models_dir, "Yawn_CNN.keras")
        self.legacy_model_path = os.path.join(self.models_dir, "EyeWatch_Final_Model.keras")
        if not os.path.isfile(self.legacy_model_path):
            backup_path = os.path.join(self.models_dir, "EyeWatch_Final_Model.backup.keras")
            if os.path.isfile(backup_path):
                self.legacy_model_path = backup_path

        self.eye_model = None
        self.yawn_model = None
        self.legacy_model = None

        self.is_loaded = False
        self.load_error: Optional[str] = None
        self._load_models()

    def _load_models(self):
        try:
            # 1. Load Eye CNN
            if os.path.isfile(self.eye_model_path):
                self.eye_model = keras.models.load_model(self.eye_model_path)
                logger.info("[EyeWatch] Eye CNN loaded successfully from %s", self.eye_model_path)
            else:
                logger.warning("[EyeWatch] Eye CNN not found at %s", self.eye_model_path)

            # 2. Load Yawn CNN
            if os.path.isfile(self.yawn_model_path):
                self.yawn_model = keras.models.load_model(self.yawn_model_path)
                logger.info("[EyeWatch] Yawn CNN loaded successfully from %s", self.yawn_model_path)
            else:
                logger.warning("[EyeWatch] Yawn CNN not found at %s", self.yawn_model_path)

            # 3. Load Legacy 4-class model if present
            if os.path.isfile(self.legacy_model_path):
                try:
                    self.legacy_model = keras.models.load_model(self.legacy_model_path)
                    logger.info("[EyeWatch] Legacy 4-class model loaded from %s", self.legacy_model_path)
                except Exception as ex:
                    logger.warning("[EyeWatch] Could not load legacy model: %s", ex)

            # Warm up models with dummy input (128x128x3)
            dummy = np.zeros((1, INPUT_SIZE[0], INPUT_SIZE[1], 3), dtype=np.float32)
            if self.eye_model is not None:
                _ = self.eye_model(dummy, training=False)
            if self.yawn_model is not None:
                _ = self.yawn_model(dummy, training=False)

            if self.eye_model is not None and self.yawn_model is not None:
                self.is_loaded = True
                self.load_error = None
            elif self.legacy_model is not None:
                self.is_loaded = True
                self.load_error = None
            else:
                self.is_loaded = False
                self.load_error = "No CNN model files could be loaded."

        except Exception as e:
            self.is_loaded = False
            self.load_error = f"Failed to load Keras models: {str(e)}"
            logger.error("[EyeWatch] Model loading failed: %s", self.load_error)

    def preprocess_cv_image(self, bgr_crop: np.ndarray) -> np.ndarray:
        """
        Preprocesses OpenCV BGR crop to RGB (1, 128, 128, 3) float32 in [0, 255].
        Models have internal Rescaling(1./255) so inputs are passed as raw RGB float32.
        """
        import cv2
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32)
        return np.expand_dims(arr, axis=0)

    def preprocess_image(self, image_data: bytes) -> np.ndarray:
        """
        Accepts raw image bytes, converts to RGB, resizes to 128x128,
        returns (1, 128, 128, 3) float32 in [0, 255].
        """
        try:
            img = Image.open(io.BytesIO(image_data))
        except Exception as e:
            raise ValueError(f"Invalid image format: {str(e)}")

        if img.mode != "RGB":
            img = img.convert("RGB")

        img = img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict_eye(self, crop_bgr: np.ndarray) -> Tuple[str, float, Dict[str, float], float]:
        """
        Runs Eye_CNN on a cropped eye region.
        Returns: (predicted_class, confidence, probabilities_dict, latency_ms)
        """
        if self.eye_model is None:
            raise RuntimeError("Eye_CNN model is not loaded.")

        tensor = self.preprocess_cv_image(crop_bgr)
        start_time = time.perf_counter()
        raw_output = self.eye_model(tensor, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        p_closed = float(raw_output[0])
        p_open = float(raw_output[1])
        probs = {"Closed": round(p_closed, 4), "Open": round(p_open, 4)}

        best_idx = int(np.argmax(raw_output))
        predicted_class = EYE_CLASSES[best_idx]
        confidence = float(raw_output[best_idx])

        return predicted_class, confidence, probs, round(latency_ms, 2)

    def predict_mouth(self, crop_bgr: np.ndarray) -> Tuple[str, float, Dict[str, float], float]:
        """
        Runs Yawn_CNN on a cropped mouth region.
        Returns: (predicted_class, confidence, probabilities_dict, latency_ms)
        """
        if self.yawn_model is None:
            raise RuntimeError("Yawn_CNN model is not loaded.")

        tensor = self.preprocess_cv_image(crop_bgr)
        start_time = time.perf_counter()
        raw_output = self.yawn_model(tensor, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        p_no_yawn = float(raw_output[0])
        p_yawn = float(raw_output[1])
        probs = {"no_yawn": round(p_no_yawn, 4), "yawn": round(p_yawn, 4)}

        best_idx = int(np.argmax(raw_output))
        predicted_class = YAWN_CLASSES[best_idx]
        confidence = float(raw_output[best_idx])

        return predicted_class, confidence, probs, round(latency_ms, 2)

    def predict_tensor(self, tensor: np.ndarray) -> Tuple[str, float, Dict[str, float], float]:
        """
        Backwards-compatible 4-class prediction on a (1, 128, 128, 3) tensor.
        Uses legacy model if available, or dual models.
        """
        start_time = time.perf_counter()
        if self.legacy_model is not None:
            # Legacy model expects [0, 1] normalized tensor
            t_norm = tensor / 255.0 if tensor.max() > 1.0 else tensor
            raw_output = self.legacy_model(t_norm, training=False).numpy()[0]
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            probabilities = {FOUR_CLASSES[i]: float(raw_output[i]) for i in range(len(FOUR_CLASSES))}
            best_idx = int(np.argmax(raw_output))
            predicted_class = FOUR_CLASSES[best_idx]
            confidence = float(raw_output[best_idx])
            return predicted_class, confidence, probabilities, round(latency_ms, 2)

        # Fallback to dual models
        p_eye = self.eye_model(tensor, training=False).numpy()[0]
        p_yawn = self.yawn_model(tensor, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        probabilities = {
            "Closed": float(p_eye[0]),
            "Open": float(p_eye[1]),
            "no_yawn": float(p_yawn[0]),
            "yawn": float(p_yawn[1]),
        }
        best_class = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_class]
        return best_class, confidence, probabilities, round(latency_ms, 2)

    def predict_bytes(self, image_data: bytes) -> Dict[str, Any]:
        """
        Full pipeline for raw image bytes: preprocess -> predict.
        """
        tensor = self.preprocess_image(image_data)
        predicted_class, confidence, probabilities, latency_ms = self.predict_tensor(tensor)
        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in probabilities.items()},
            "latency_ms": latency_ms,
        }

# Singleton instance getter
def get_model() -> EyeWatchModel:
    if EyeWatchModel._instance is None:
        EyeWatchModel._instance = EyeWatchModel()
    return EyeWatchModel._instance

CLASSES = FOUR_CLASSES
