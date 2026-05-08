from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional, Callable

import cv2
import numpy as np

from core.hand_tracker import HandLandmarks, THUMB_TIP, INDEX_TIP, WRIST
from config.settings import CalibrationConfig

logger = logging.getLogger(__name__)


def _dist(a: tuple, b: tuple) -> float:
    import math
    return math.hypot(a[0] - b[0], a[1] - b[1])


class CalibrationSession:
    """
    Interactive 3-step calibration.
    Call update(frame, landmarks) each frame; it returns True when done.
    """

    STEPS = [
        ("Open Palm",  "Hold your open hand in the center of frame", 2.5),
        ("Pinch",      "Pinch your thumb and index finger together",  2.5),
        ("Relax",      "Relax your hand naturally",                   2.0),
    ]

    def __init__(self, config: CalibrationConfig, on_done: Optional[Callable] = None):
        self._config = config
        self._on_done = on_done
        self._step = 0
        self._step_start: float = 0.0
        self._pinch_samples: list[float] = []
        self._running = False
        self._done = False
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def start(self) -> None:
        self._step = 0
        self._step_start = time.monotonic()
        self._pinch_samples = []
        self._running = True
        self._done = False
        logger.info("Calibration started.")

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_done(self) -> bool:
        return self._done

    def update(self, frame: np.ndarray, landmarks: Optional[HandLandmarks]) -> bool:
        if not self._running or self._done:
            return self._done

        now = time.monotonic()
        elapsed = now - self._step_start
        step_name, prompt, duration = self.STEPS[self._step]
        remaining = max(0.0, duration - elapsed)

        # Collect pinch samples during step 1
        if self._step == 1 and landmarks is not None:
            d = _dist(landmarks.get(THUMB_TIP), landmarks.get(INDEX_TIP))
            self._pinch_samples.append(d)

        self._draw_calibration_overlay(frame, step_name, prompt, remaining, self._step)

        if elapsed >= duration:
            self._step += 1
            self._step_start = now
            if self._step >= len(self.STEPS):
                self._finish()
                return True

        return False

    def _finish(self) -> None:
        self._running = False
        self._done = True

        if self._pinch_samples:
            avg = sum(self._pinch_samples) / len(self._pinch_samples)
            self._config.pinch_threshold = round(avg * 1.3, 4)
            logger.info("Calibrated pinch threshold: %.4f", self._config.pinch_threshold)

        self._config.calibrated = True
        self._save()

        if self._on_done:
            self._on_done(self._config)

    def _save(self) -> None:
        path = Path(self._config.calibration_file)
        try:
            data = {
                "pinch_threshold": self._config.pinch_threshold,
                "palm_open_threshold": self._config.palm_open_threshold,
                "calibrated": True,
            }
            with path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Calibration saved to %s", path)
        except OSError as e:
            logger.warning("Calibration save failed: %s", e)

    def _draw_calibration_overlay(
        self,
        frame: np.ndarray,
        step_name: str,
        prompt: str,
        remaining: float,
        step_idx: int,
    ) -> None:
        h, w = frame.shape[:2]

        # Dark overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 20), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # Title
        cv2.putText(frame, "CALIBRATION", (w // 2 - 120, 60),
                    self._font, 1.0, (0, 255, 140), 2, cv2.LINE_AA)

        # Step indicator
        step_text = f"Step {step_idx + 1} of {len(self.STEPS)}: {step_name}"
        cv2.putText(frame, step_text, (w // 2 - 160, h // 2 - 50),
                    self._font, 0.75, (200, 200, 200), 1, cv2.LINE_AA)

        # Prompt
        (tw, _), _ = cv2.getTextSize(prompt, self._font, 0.65, 1)
        cv2.putText(frame, prompt, ((w - tw) // 2, h // 2),
                    self._font, 0.65, (0, 220, 255), 1, cv2.LINE_AA)

        # Countdown ring
        duration = self.STEPS[step_idx][2]
        progress = 1.0 - remaining / duration
        cx, cy, r = w // 2, h // 2 + 70, 40
        cv2.circle(frame, (cx, cy), r, (30, 30, 60), 3)
        angle = int(360 * progress)
        if angle > 0:
            # Draw arc segments to simulate progress ring
            for deg in range(0, angle, 3):
                rad = np.radians(deg - 90)
                px = int(cx + r * np.cos(rad))
                py = int(cy + r * np.sin(rad))
                cv2.circle(frame, (px, py), 2, (0, 255, 140), -1)

        cv2.putText(frame, f"{remaining:.1f}s", (cx - 18, cy + 7),
                    self._font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)


def load_calibration(config: CalibrationConfig) -> None:
    path = Path(config.calibration_file)
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        config.pinch_threshold = float(data.get("pinch_threshold", config.pinch_threshold))
        config.palm_open_threshold = float(data.get("palm_open_threshold", config.palm_open_threshold))
        config.calibrated = bool(data.get("calibrated", False))
        logger.info("Calibration loaded from %s (pinch=%.4f)", path, config.pinch_threshold)
    except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
        logger.warning("Calibration load failed: %s", e)
