# core/camera.py
# Responsible solely for opening the webcam and delivering frames.
# No processing happens here — that separation keeps the module testable
# and makes swapping to an IP camera or video file trivial.

import logging
import cv2
import numpy as np
from config.settings import CameraConfig

logger = logging.getLogger(__name__)


class Camera:
    """
    Wraps OpenCV VideoCapture with clean lifecycle management.

    Usage:
        cam = Camera(config)
        cam.open()
        frame = cam.read_frame()   # returns None if capture fails
        cam.release()

    Or use as a context manager:
        with Camera(config) as cam:
            frame = cam.read_frame()
    """

    def __init__(self, config: CameraConfig):
        self._config = config
        self._cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the webcam and configure resolution / FPS."""
        self._cap = cv2.VideoCapture(self._config.device_index)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self._config.device_index}. "
                "Ensure the webcam is connected and not in use by another process."
            )

        # Request the desired resolution and FPS from the driver.
        # The driver may silently ignore unsupported values, so we log what
        # was actually negotiated.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.target_fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Camera opened — resolution: %dx%d  FPS: %.1f",
            actual_w, actual_h, actual_fps,
        )

    def release(self) -> None:
        """Release the webcam resource."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("Camera released.")

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    def read_frame(self) -> np.ndarray | None:
        """
        Capture and return one BGR frame.

        Returns None if the camera is not open or the read fails —
        callers should handle None gracefully instead of crashing.
        """
        if self._cap is None or not self._cap.isOpened():
            return None

        success, frame = self._cap.read()
        if not success:
            logger.warning("Failed to read frame from camera.")
            return None

        # Flip horizontally so the display acts like a mirror.
        # This makes hand movements feel natural — moving your hand right
        # moves the cursor right on screen.
        return cv2.flip(frame, 1)

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()
