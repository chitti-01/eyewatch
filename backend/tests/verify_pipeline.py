"""
EyeWatch Complete Pipeline Verification Suite.
Tests:
1. Model loading & health
2. Eye_CNN classification on test dataset images
3. Yawn_CNN classification on test dataset images
4. Face landmark & region extraction on real driver frames
5. Drowsiness state machine transitions (open -> closed -> open recovery)
6. Reset & threshold behavior
"""

import os
import sys
import time
import cv2
import numpy as np

# Ensure backend is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.model_loader import get_model
from app.detector import detect_regions_and_classify
from app.drowsiness_tracker import get_tracker

def test_models():
    print("=" * 60)
    print("TEST 1: Model Loading & Direct Inference")
    print("=" * 60)
    model = get_model()
    assert model.is_loaded, f"Model failed to load: {model.load_error}"
    assert model.eye_model is not None, "Eye_CNN is None"
    assert model.yawn_model is not None, "Yawn_CNN is None"
    print("PASS: Eye_CNN and Yawn_CNN loaded successfully.")

    # Test Eye Closed image
    closed_path = r"F:\archive\dataset_new\test\Closed\_107.jpg"
    img_closed = cv2.imread(closed_path)
    state, conf, probs, lat = model.predict_eye(img_closed)
    print(f"Closed Image ({closed_path}): State={state}, Conf={conf:.4f}, Probs={probs}, Latency={lat}ms")
    assert state == "Closed", f"Expected Closed, got {state}"
    assert conf > 0.8, f"Expected high confidence for Closed, got {conf}"

    # Test Eye Open image
    open_path = r"F:\archive\dataset_new\test\Open\_107.jpg"
    img_open = cv2.imread(open_path)
    state, conf, probs, lat = model.predict_eye(img_open)
    print(f"Open Image ({open_path}): State={state}, Conf={conf:.4f}, Probs={probs}, Latency={lat}ms")
    assert state == "Open", f"Expected Open, got {state}"
    assert conf > 0.8, f"Expected high confidence for Open, got {conf}"

    # Test Mouth no_yawn image
    mouth_test_dir = r"E:\DL_Project\backend\training\data\mouth\test\no_yawn"
    sample_noyawn = os.path.join(mouth_test_dir, os.listdir(mouth_test_dir)[0])
    img_noyawn = cv2.imread(sample_noyawn)
    state, conf, probs, lat = model.predict_mouth(img_noyawn)
    print(f"No Yawn Image ({sample_noyawn}): State={state}, Conf={conf:.4f}, Probs={probs}, Latency={lat}ms")
    assert state == "no_yawn", f"Expected no_yawn, got {state}"

    # Test Mouth yawn image
    yawn_test_dir = r"E:\DL_Project\backend\training\data\mouth\test\yawn"
    sample_yawn = os.path.join(yawn_test_dir, os.listdir(yawn_test_dir)[0])
    img_yawn = cv2.imread(sample_yawn)
    state, conf, probs, lat = model.predict_mouth(img_yawn)
    print(f"Yawn Image ({sample_yawn}): State={state}, Conf={conf:.4f}, Probs={probs}, Latency={lat}ms")
    assert state == "yawn", f"Expected yawn, got {state}"

    print("PASS: Direct model inference tests passed successfully!\n")

def test_driver_frame_detection():
    print("=" * 60)
    print("TEST 2: Driver Frame Face, Eye & Mouth Detection")
    print("=" * 60)
    # A real driver webcam frame from train/no_yawn
    frame_dir = r"F:\archive\dataset_new\train\no_yawn"
    frame_path = os.path.join(frame_dir, os.listdir(frame_dir)[0])
    frame = cv2.imread(frame_path)
    assert frame is not None, f"Could not load {frame_path}"

    det = detect_regions_and_classify(frame)
    print("Detection Result:")
    print(f"  Face Detected: {det['face_detected']}")
    print(f"  Face Box: {det['face_box']}")
    print(f"  Eye Box: {det['eye_box']}")
    print(f"  Mouth Box: {det['mouth_box']}")
    print(f"  Eye State: {det['eye_state']} ({det['eye_confidence']*100:.1f}%)")
    print(f"  Eye Probs: {det['eye_probabilities']}")
    print(f"  Yawn State: {det['yawn_state']} ({det['yawn_confidence']*100:.1f}%)")
    print(f"  Yawn Probs: {det['yawn_probabilities']}")
    print(f"  Latency: {det['latency_ms']}ms")

    assert det['face_detected'] is True, "Expected face to be detected in driver frame"
    assert det['face_box'] is not None
    assert det['eye_box'] is not None
    assert det['mouth_box'] is not None
    print("PASS: Driver frame detection and ROI classification passed successfully!\n")

def test_tracker_state_transitions():
    print("=" * 60)
    print("TEST 3: Drowsiness State Machine & Timer Strictness")
    print("=" * 60)
    tracker = get_tracker()
    tracker.reset()

    # Case 1: Driver alert and attentive (eyes open, no yawn)
    d1 = tracker.update(eye_closed=False, mouth_yawn=False, face_detected=True)
    print("1. Eyes Open Frame:")
    print(f"   Level: {d1['drowsiness_level']} | Score: {d1['drowsiness_score']} | ClosedSec: {d1['consecutive_closed_seconds']}")
    assert d1["drowsiness_level"] == "Normal"
    assert d1["consecutive_closed_seconds"] == 0.0
    assert d1["drowsiness_score"] <= 40.0

    # Case 2: Quick Blink (eye closed for 0.15s, then open)
    tracker.update(eye_closed=True, mouth_yawn=False, face_detected=True)
    time.sleep(0.15)
    d_blink = tracker.update(eye_closed=False, mouth_yawn=False, face_detected=True)
    print("2. After Quick Blink:")
    print(f"   Level: {d_blink['drowsiness_level']} | Blinks: {d_blink['total_blinks']} | ClosedSec: {d_blink['consecutive_closed_seconds']}")
    assert d_blink["consecutive_closed_seconds"] == 0.0, "Timer must be 0.0 when eyes open"
    assert d_blink["total_blinks"] == 1, "Blink must be counted"

    # Case 3: Sustained eye closure reaching Warning
    print("3. Testing Sustained Closure Escalation (Warning >= 1.2s, Critical >= 2.2s):")
    tracker.update(eye_closed=True, mouth_yawn=False, face_detected=True)
    time.sleep(1.3)
    d_warn = tracker.update(eye_closed=True, mouth_yawn=False, face_detected=True)
    print(f"   At 1.3s: Level: {d_warn['drowsiness_level']} | Score: {d_warn['drowsiness_score']} | ClosedSec: {d_warn['consecutive_closed_seconds']}")
    assert d_warn["drowsiness_level"] == "Warning"
    assert d_warn["consecutive_closed_seconds"] >= 1.2

    # Case 4: Sustained eye closure reaching Critical
    time.sleep(1.0) # total > 2.3s
    d_crit = tracker.update(eye_closed=True, mouth_yawn=False, face_detected=True)
    print(f"   At 2.3s: Level: {d_crit['drowsiness_level']} | Score: {d_crit['drowsiness_score']} | ClosedSec: {d_crit['consecutive_closed_seconds']}")
    assert d_crit["drowsiness_level"] == "Critical"
    assert d_crit["consecutive_closed_seconds"] >= 2.2
    assert d_crit["drowsiness_score"] == 100.0

    # Case 5: Immediate recovery when driver reopens eyes
    d_rec = tracker.update(eye_closed=False, mouth_yawn=False, face_detected=True)
    print("4. Recovery (Driver opens eyes):")
    print(f"   Level: {d_rec['drowsiness_level']} | Score: {d_rec['drowsiness_score']} | ClosedSec: {d_rec['consecutive_closed_seconds']}")
    assert d_rec["drowsiness_level"] == "Normal", "Must return to Normal when eyes are open"
    assert d_rec["consecutive_closed_seconds"] == 0.0, "Closure timer must IMMEDIATELY reset to 0.0"
    assert d_rec["drowsiness_score"] <= 40.0

    # Case 6: Face lost resets timers
    d_lost = tracker.update(eye_closed=True, mouth_yawn=True, face_detected=False)
    print("5. Face Lost (searching face):")
    print(f"   Level: {d_lost['drowsiness_level']} | ClosedSec: {d_lost['consecutive_closed_seconds']}")
    assert d_lost["consecutive_closed_seconds"] == 0.0

    print("PASS: Drowsiness state machine & timer tests passed successfully!\n")

if __name__ == "__main__":
    test_models()
    test_driver_frame_detection()
    test_tracker_state_transitions()
    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
