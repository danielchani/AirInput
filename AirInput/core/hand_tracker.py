from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config.settings import TrackingConfig

logger = logging.getLogger(__name__)

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


@dataclass
class HandLandmarks:
    raw: list
    points: dict

    @classmethod
    def from_list(cls, landmark_list: list) -> "HandLandmarks":
        points = {i: (lm[0], lm[1]) for i, lm in enumerate(landmark_list)}
        return cls(raw=landmark_list, points=points)

    def get(self, landmark_id: int) -> tuple[float, float]:
        return self.points[landmark_id]


class HandTracker:
    def __init__(self, config: TrackingConfig):
        self._config = config
        self._hands = None
        self._use_legacy = False

    def start(self) -> None:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._start_legacy(mp)
        else:
            self._start_tasks()

    def _start_legacy(self, mp) -> None:
        self._mp_hands_module = mp.solutions.hands
        self._hands = self._mp_hands_module.Hands(
            static_image_mode=False,
            max_num_hands=self._config.max_hands,
            model_complexity=self._config.model_complexity,
            min_detection_confidence=self._config.min_detection_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._use_legacy = True
        logger.info("Hand tracker started (legacy solutions API).")

    def _start_tasks(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        import os

        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            import urllib.request
            logger.info("Downloading hand landmark model (~8MB)...")
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )
            urllib.request.urlretrieve(url, model_path)
            logger.info("Model downloaded.")

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_hands=self._config.max_hands,
            min_hand_detection_confidence=self._config.min_detection_confidence,
            min_hand_presence_confidence=self._config.min_detection_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._hands = mp_vision.HandLandmarker.create_from_options(options)
        self._use_legacy = False
        logger.info("Hand tracker started (Tasks API).")

    def stop(self) -> None:
        if self._hands:
            self._hands.close()
            logger.info("Hand tracker stopped.")

    def process(
        self, frame: np.ndarray
    ) -> tuple[Optional[HandLandmarks], Optional[HandLandmarks]]:
        """Returns (primary_hand, secondary_hand). Either may be None."""
        if self._use_legacy:
            return self._process_legacy(frame)
        return self._process_tasks(frame)

    def _process_legacy(
        self, frame: np.ndarray
    ) -> tuple[Optional[HandLandmarks], Optional[HandLandmarks]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True
        if not results.multi_hand_landmarks:
            return None, None
        hands = results.multi_hand_landmarks
        lm1 = HandLandmarks.from_list([(p.x, p.y, p.z) for p in hands[0].landmark])
        lm2 = HandLandmarks.from_list([(p.x, p.y, p.z) for p in hands[1].landmark]) if len(hands) > 1 else None
        return lm1, lm2

    def _process_tasks(
        self, frame: np.ndarray
    ) -> tuple[Optional[HandLandmarks], Optional[HandLandmarks]]:
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._hands.detect(mp_image)
        if not results.hand_landmarks:
            return None, None
        lms = results.hand_landmarks
        lm1 = HandLandmarks.from_list([(p.x, p.y, p.z) for p in lms[0]])
        lm2 = HandLandmarks.from_list([(p.x, p.y, p.z) for p in lms[1]]) if len(lms) > 1 else None
        return lm1, lm2

    def draw_landmarks(
        self,
        frame: np.ndarray,
        landmarks: HandLandmarks,
        color: tuple[int, int, int] = (0, 200, 120),
        glow: bool = True,
    ) -> None:
        h, w = frame.shape[:2]
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks.raw]

        if glow:
            glow_layer = np.zeros_like(frame, dtype=np.uint8)
            for s, e in HAND_CONNECTIONS:
                cv2.line(glow_layer, pts[s], pts[e], color, 3)
            for pt in pts:
                cv2.circle(glow_layer, pt, 6, color, -1)
            blurred = cv2.GaussianBlur(glow_layer, (15, 15), 0)
            frame[:] = cv2.addWeighted(frame, 1.0, blurred, 0.85, 0)

        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], color, 1)
        for pt in pts:
            cv2.circle(frame, pt, 4, color, -1)
        cv2.circle(frame, pts[INDEX_TIP], 6, (255, 255, 255), 1)
