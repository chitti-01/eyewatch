"""
EyeWatch Drowsiness Detection Logic.
Maintains stateful, time-based drowsiness monitoring separately from CNN inference.
Strictly manages state transitions to prevent false positives and infinite timer accumulation.
Distinguishes between Normal, Warning, and Critical states.
"""

import time
from typing import Dict, Any, List, Optional
from threading import Lock

class DrowsinessTracker:
    def __init__(
        self,
        eye_closed_warning_sec: float = 1.2,
        eye_closed_critical_sec: float = 2.2,
        yawn_min_duration_sec: float = 1.5,
        yawn_window_sec: float = 60.0,
        yawn_warning_count: int = 2,
        yawn_critical_count: int = 4,
    ):
        self.lock = Lock()
        # Configurable Thresholds
        self.eye_closed_warning_sec = eye_closed_warning_sec
        self.eye_closed_critical_sec = eye_closed_critical_sec
        self.yawn_min_duration_sec = yawn_min_duration_sec
        self.yawn_window_sec = yawn_window_sec
        self.yawn_warning_count = yawn_warning_count
        self.yawn_critical_count = yawn_critical_count

        # Session timing
        self.session_start_time = time.time()
        self.last_frame_time: Optional[float] = None

        # Eye tracking state
        self.is_eye_closed = False
        self.eye_closed_start: Optional[float] = None
        self.consecutive_closed_duration: float = 0.0
        self.total_blinks: int = 0

        # Yawn tracking state
        self.is_yawning = False
        self.yawn_start_time: Optional[float] = None
        self.current_yawn_duration: float = 0.0
        self.completed_yawns: List[float] = []  # timestamps of completed valid yawns
        self.total_yawns: int = 0

        # Safety disclaimer
        self.disclaimer = (
            "EyeWatch is an AI-assisted driver monitoring research demonstration. "
            "It does not medically confirm sleep and cannot guarantee accident prevention."
        )

    def update(self, eye_closed: bool, mouth_yawn: bool, face_detected: bool = True) -> Dict[str, Any]:
        """
        Updates state with current frame's classification results.
        Enforces strict state transitions and immediate timer resets.
        """
        with self.lock:
            now = time.time()
            self.last_frame_time = now

            # 1. Clean up yawns older than the rolling window
            window_cutoff = now - self.yawn_window_sec
            self.completed_yawns = [t for t in self.completed_yawns if t >= window_cutoff]

            # 2. Handle Case: Face not detected or lost
            if not face_detected:
                # Driver is not facing camera: reset active eye closure timer immediately
                self.is_eye_closed = False
                self.eye_closed_start = None
                self.consecutive_closed_duration = 0.0
                self.is_yawning = False
                self.yawn_start_time = None
                self.current_yawn_duration = 0.0
                session_duration = max(0.0, now - self.session_start_time)

                return {
                    "drowsiness_level": "Normal",
                    "status_message": "Searching for driver face. Please face the camera.",
                    "drowsiness_score": 0.0,
                    "consecutive_closed_seconds": 0.0,
                    "is_eye_closed": False,
                    "is_yawning": False,
                    "recent_yawns_count": len(self.completed_yawns),
                    "total_yawns": self.total_yawns,
                    "total_blinks": self.total_blinks,
                    "session_duration_seconds": round(session_duration, 1),
                    "disclaimer": self.disclaimer,
                }

            # 3. Eye State Transition Logic
            if eye_closed:
                if not self.is_eye_closed:
                    # Transition: OPEN -> CLOSED
                    self.is_eye_closed = True
                    self.eye_closed_start = now
                    self.consecutive_closed_duration = 0.0
                else:
                    # Continued CLOSED state
                    if self.eye_closed_start is not None:
                        self.consecutive_closed_duration = max(0.0, now - self.eye_closed_start)
            else:
                # Eyes are currently OPEN
                if self.is_eye_closed:
                    # Transition: CLOSED -> OPEN
                    if self.eye_closed_start is not None:
                        closed_dur = now - self.eye_closed_start
                        # Standard blink: typically between 0.1s and 0.5s
                        if 0.08 <= closed_dur < self.eye_closed_warning_sec:
                            self.total_blinks += 1
                # STRICT RESET: When eyes are open, consecutive closed duration is ALWAYS 0.0
                self.is_eye_closed = False
                self.eye_closed_start = None
                self.consecutive_closed_duration = 0.0

            # 4. Yawn State Transition Logic
            if mouth_yawn:
                if not self.is_yawning:
                    # Transition: NOT YAWNING -> YAWNING
                    self.is_yawning = True
                    self.yawn_start_time = now
                    self.current_yawn_duration = 0.0
                else:
                    # Continued YAWNING state
                    if self.yawn_start_time is not None:
                        self.current_yawn_duration = max(0.0, now - self.yawn_start_time)
            else:
                # Mouth is neutral (not yawning)
                if self.is_yawning:
                    # Transition: YAWNING -> NOT YAWNING
                    if self.yawn_start_time is not None:
                        yawn_dur = now - self.yawn_start_time
                        if yawn_dur >= self.yawn_min_duration_sec:
                            self.completed_yawns.append(now)
                            self.total_yawns += 1
                self.is_yawning = False
                self.yawn_start_time = None
                self.current_yawn_duration = 0.0

            recent_yawns_count = len(self.completed_yawns)

            # 5. Stateful Drowsiness Assessment
            level = "Normal"
            message = "Normal driver vigilance. Eyes open, driver attentive."
            score = 15.0

            # Eye closure severity evaluation
            if self.consecutive_closed_duration >= self.eye_closed_critical_sec:
                level = "Critical"
                message = f"CRITICAL HAZARD: Eyes closed for {self.consecutive_closed_duration:.1f}s! Wake up!"
                score = 100.0
            elif self.consecutive_closed_duration >= self.eye_closed_warning_sec:
                level = "Warning"
                message = f"WARNING: Eyes closed for {self.consecutive_closed_duration:.1f}s. Possible microsleep."
                fraction = (self.consecutive_closed_duration - self.eye_closed_warning_sec) / max(0.1, (self.eye_closed_critical_sec - self.eye_closed_warning_sec))
                score = 55.0 + min(35.0, fraction * 35.0)

            # Yawn severity evaluation (if eye closure is not already critical)
            elif recent_yawns_count >= self.yawn_critical_count:
                level = "Critical"
                message = f"HIGH FATIGUE: {recent_yawns_count} yawns detected within {int(self.yawn_window_sec)}s. Pull over safely!"
                score = 85.0
            elif recent_yawns_count >= self.yawn_warning_count:
                level = "Warning"
                message = f"CAUTION: Repeated yawning detected ({recent_yawns_count} times). Driver fatigue rising."
                score = 50.0 + (recent_yawns_count * 8.0)
            elif self.is_yawning and self.current_yawn_duration >= 1.2:
                level = "Warning"
                message = "Yawn in progress. Driver displaying tiredness."
                score = 45.0
            else:
                level = "Normal"
                message = "Normal driver vigilance. Eyes open, driver attentive."
                score = 15.0

            session_duration = max(0.0, now - self.session_start_time)

            return {
                "drowsiness_level": level,
                "status_message": message,
                "drowsiness_score": min(100.0, max(0.0, round(score, 1))),
                "consecutive_closed_seconds": round(self.consecutive_closed_duration, 2),
                "is_eye_closed": self.is_eye_closed,
                "is_yawning": self.is_yawning,
                "recent_yawns_count": recent_yawns_count,
                "total_yawns": self.total_yawns,
                "total_blinks": self.total_blinks,
                "session_duration_seconds": round(session_duration, 1),
                "disclaimer": self.disclaimer,
            }

    def reset(self):
        with self.lock:
            self.session_start_time = time.time()
            self.last_frame_time = None
            self.is_eye_closed = False
            self.eye_closed_start = None
            self.consecutive_closed_duration = 0.0
            self.total_blinks = 0
            self.is_yawning = False
            self.yawn_start_time = None
            self.current_yawn_duration = 0.0
            self.completed_yawns.clear()
            self.total_yawns = 0

    def update_settings(self, settings: Dict[str, Any]):
        with self.lock:
            if "eye_closed_warning_sec" in settings:
                self.eye_closed_warning_sec = float(settings["eye_closed_warning_sec"])
            if "eye_closed_critical_sec" in settings:
                self.eye_closed_critical_sec = float(settings["eye_closed_critical_sec"])
            if "yawn_min_duration_sec" in settings:
                self.yawn_min_duration_sec = float(settings["yawn_min_duration_sec"])
            if "yawn_window_sec" in settings:
                self.yawn_window_sec = float(settings["yawn_window_sec"])
            if "yawn_warning_count" in settings:
                self.yawn_warning_count = int(settings["yawn_warning_count"])
            if "yawn_critical_count" in settings:
                self.yawn_critical_count = int(settings["yawn_critical_count"])

    def get_settings(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "eye_closed_warning_sec": self.eye_closed_warning_sec,
                "eye_closed_critical_sec": self.eye_closed_critical_sec,
                "yawn_min_duration_sec": self.yawn_min_duration_sec,
                "yawn_window_sec": self.yawn_window_sec,
                "yawn_warning_count": self.yawn_warning_count,
                "yawn_critical_count": self.yawn_critical_count,
            }

# Singleton instance
_tracker_instance: Optional[DrowsinessTracker] = None

def get_tracker() -> DrowsinessTracker:
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = DrowsinessTracker()
    return _tracker_instance
