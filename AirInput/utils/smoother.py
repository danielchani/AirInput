from __future__ import annotations

from typing import Optional
from core.hand_tracker import HandLandmarks


class LandmarkSmoother:
    """
    Exponential moving average over raw MediaPipe landmark coordinates.
    Applied before gesture classification to remove per-frame jitter.

    alpha = 1.0  → no smoothing (raw positions)
    alpha = 0.5  → moderate smoothing, good balance
    alpha = 0.2  → heavy smoothing (slow but very stable)
    """

    def __init__(self, alpha: float = 0.55):
        self._alpha = alpha
        self._buf: Optional[list] = None

    def smooth(self, landmarks: Optional[HandLandmarks]) -> Optional[HandLandmarks]:
        if landmarks is None:
            self._buf = None
            return None

        raw = landmarks.raw
        if self._buf is None or len(self._buf) != len(raw):
            self._buf = [list(pt) for pt in raw]
            return landmarks

        a = self._alpha
        smoothed = []
        for i, pt in enumerate(raw):
            sp = self._buf[i]
            new_pt = [a * pt[j] + (1.0 - a) * sp[j] for j in range(len(pt))]
            self._buf[i] = new_pt
            smoothed.append(tuple(new_pt))

        return HandLandmarks.from_list(smoothed)

    def reset(self) -> None:
        self._buf = None
