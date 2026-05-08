from __future__ import annotations

import time
import math
from collections import deque
from typing import Optional

import cv2
import numpy as np

from gestures.recognizer import Gesture, GestureResult
from config.settings import OverlayConfig

# Gesture display metadata: (emoji-like label, action description)
_GESTURE_META: dict[Gesture, tuple[str, str]] = {
    Gesture.NONE:           ("--",   "No gesture"),
    Gesture.POINTING:       ("PTR",  "Move cursor"),
    Gesture.PINCH:          ("PCH",  "Left click"),
    Gesture.RIGHT_CLICK:    ("RCK",  "Right click"),
    Gesture.OPEN_PALM:      ("PALM", "Disable control"),
    Gesture.FIST:           ("FIST", "Drag / hold"),
    Gesture.VICTORY:        ("VIC",  "Scroll"),
    Gesture.THUMBS_UP:      ("THB",  "Confirm / Enter"),
    Gesture.ROCK_ON:        ("ROCK", "Media play/pause"),
    Gesture.THREE_FINGERS:  ("3FNG", "Task View"),
    Gesture.SWIPE_LEFT:     ("SWL",  "Back"),
    Gesture.SWIPE_RIGHT:    ("SWR",  "Forward"),
    Gesture.SWIPE_UP:       ("SWU",  "Show desktop"),
    Gesture.VOLUME_CONTROL: ("VOL",  "System volume"),
    Gesture.SCREENSHOT:     ("SCRN", "Screenshot"),
}


class OverlayRenderer:
    def __init__(self, config: OverlayConfig):
        self._cfg = config
        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._mono = cv2.FONT_HERSHEY_PLAIN

        self._fps_timer = time.monotonic()
        self._fps_count = 0
        self._fps_display = 0.0

        # Cursor trail
        self._trail: deque[tuple[int, int]] = deque(maxlen=config.trail_length)

        # Click pulse animation
        self._pulse_at: Optional[tuple[int, int]] = None
        self._pulse_start: float = 0.0
        self._pulse_duration: float = 0.35

        # Volume bar slide-in
        self._vol_visible: bool = False
        self._vol_slide: float = 0.0   # 0=hidden, 1=fully visible
        self._vol_level: float = 0.5

        # Swipe flash
        self._swipe_flash_until: float = 0.0
        self._swipe_text: str = ""

        # Screenshot flash
        self._screenshot_flash_until: float = 0.0

    # ------------------------------------------------------------------ #
    #  Main entry                                                          #
    # ------------------------------------------------------------------ #

    def render(
        self,
        frame: np.ndarray,
        result: GestureResult,
        control_enabled: bool,
        fps_override: Optional[float] = None,
        volume_level: float = 0.5,
    ) -> np.ndarray:
        now = time.monotonic()
        self._update_fps()
        fps = fps_override if fps_override is not None else self._fps_display

        h, w = frame.shape[:2]

        # Dark vignette when disabled
        if not control_enabled:
            self._draw_vignette(frame)

        # Cursor trail
        if self._cfg.show_cursor_dot and result.cursor_position is not None:
            cx = int(result.cursor_position[0] * w)
            cy = int(result.cursor_position[1] * h)
            self._trail.append((cx, cy))
            if result.gesture == Gesture.PINCH:
                self._pulse_at = (cx, cy)
                self._pulse_start = now
        else:
            pass  # keep trail fading naturally

        if self._cfg.show_trail:
            self._draw_trail(frame, result.gesture)

        if self._cfg.show_cursor_dot and result.cursor_position is not None:
            self._draw_cursor_dot(frame, result.cursor_position, result.gesture)

        # Click pulse
        self._draw_pulse(frame, now)

        # Swipe gestures
        if result.gesture in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT, Gesture.SWIPE_UP):
            meta = _GESTURE_META[result.gesture]
            self._swipe_text = meta[1]
            self._swipe_flash_until = now + 0.7

        if result.gesture == Gesture.SCREENSHOT:
            self._screenshot_flash_until = now + 0.5

        self._draw_swipe_flash(frame, now)
        self._draw_screenshot_flash(frame, now)

        # Volume
        vol_active = result.gesture == Gesture.VOLUME_CONTROL
        self._update_volume_slide(vol_active, volume_level, now)
        self._draw_volume_bar(frame)

        # HUD panels (drawn last so always on top)
        self._draw_status_bar(frame, control_enabled, fps)
        if self._cfg.show_gesture_label:
            self._draw_gesture_chip(frame, result.gesture, control_enabled)

        return frame

    # ------------------------------------------------------------------ #
    #  HUD — status bar                                                    #
    # ------------------------------------------------------------------ #

    def _draw_status_bar(
        self, frame: np.ndarray, enabled: bool, fps: float
    ) -> None:
        h, w = frame.shape[:2]
        bar_h = 48

        color = self._cfg.color_active if enabled else self._cfg.color_inactive
        dark = self._darken(color, 0.18)

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), dark, -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Glowing left accent bar
        cv2.rectangle(frame, (0, 0), (4, bar_h), color, -1)
        self._glow_rect(frame, (0, 0), (4, bar_h), color, blur=9)

        # App name
        cv2.putText(frame, "AIR", (14, 32), self._font, 1.0, color, 2, cv2.LINE_AA)
        cv2.putText(frame, "INPUT", (68, 32), self._font, 1.0, (200, 200, 200), 2, cv2.LINE_AA)

        # Status dot + label
        dot_x, dot_y = 165, 24
        dot_color = color if enabled else (80, 80, 255)
        pulse_r = 7 + int(3 * abs(math.sin(time.monotonic() * 3.5)))
        cv2.circle(frame, (dot_x, dot_y), pulse_r, dot_color, -1)
        self._glow_circle(frame, (dot_x, dot_y), pulse_r + 4, dot_color)
        label = "ACTIVE" if enabled else "PAUSED"
        cv2.putText(frame, label, (dot_x + 14, 30), self._font, 0.55, (210, 210, 210), 1, cv2.LINE_AA)

        # FPS counter (right side)
        if self._cfg.show_fps:
            fps_text = f"{fps:.0f} FPS"
            tw, _ = cv2.getTextSize(fps_text, self._font, 0.5, 1)[0]
            fps_color = (0, 255, 120) if fps >= 25 else (0, 200, 255) if fps >= 15 else (60, 60, 255)
            cv2.putText(frame, fps_text, (w - tw - 12, 30), self._font, 0.5, fps_color, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    #  HUD — gesture chip                                                  #
    # ------------------------------------------------------------------ #

    def _draw_gesture_chip(
        self, frame: np.ndarray, gesture: Gesture, enabled: bool
    ) -> None:
        h, w = frame.shape[:2]
        meta = _GESTURE_META.get(gesture, ("?", str(gesture)))
        tag, action = meta
        text = f"[ {tag} ]  {action}"

        font_scale = 0.58
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, self._font, font_scale, thickness)

        pad_x, pad_y = 14, 10
        rx1 = 10
        ry1 = h - th - pad_y * 2 - 8
        rx2 = rx1 + tw + pad_x * 2
        ry2 = h - 8

        color = self._gesture_color(gesture)

        overlay = frame.copy()
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (10, 10, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, 1)
        self._glow_rect(frame, (rx1, ry1), (rx2, ry2), color, blur=7)
        cv2.putText(
            frame, text, (rx1 + pad_x, ry2 - pad_y),
            self._font, font_scale, color, thickness, cv2.LINE_AA
        )

    # ------------------------------------------------------------------ #
    #  Cursor trail                                                        #
    # ------------------------------------------------------------------ #

    def _draw_trail(self, frame: np.ndarray, gesture: Gesture) -> None:
        pts = list(self._trail)
        if len(pts) < 2:
            return
        color = self._gesture_color(gesture)
        n = len(pts)
        for i in range(1, n):
            alpha = i / n
            c = tuple(int(v * alpha * 0.7) for v in color)
            r = max(1, int(4 * alpha))
            cv2.line(frame, pts[i - 1], pts[i], c, r, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    #  Cursor dot                                                          #
    # ------------------------------------------------------------------ #

    def _draw_cursor_dot(
        self,
        frame: np.ndarray,
        norm: tuple[float, float],
        gesture: Gesture,
    ) -> None:
        h, w = frame.shape[:2]
        cx, cy = int(norm[0] * w), int(norm[1] * h)
        color = self._gesture_color(gesture)
        r = 20 if gesture in (Gesture.PINCH, Gesture.RIGHT_CLICK) else 13
        self._glow_circle(frame, (cx, cy), r + 6, color)
        cv2.circle(frame, (cx, cy), r, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)

    # ------------------------------------------------------------------ #
    #  Click pulse                                                         #
    # ------------------------------------------------------------------ #

    def _draw_pulse(self, frame: np.ndarray, now: float) -> None:
        if self._pulse_at is None:
            return
        elapsed = now - self._pulse_start
        if elapsed > self._pulse_duration:
            self._pulse_at = None
            return
        t = elapsed / self._pulse_duration
        r = int(8 + 40 * t)
        alpha = max(0.0, 1.0 - t)
        color = self._cfg.color_pinch
        c_scaled = tuple(int(v * alpha) for v in color)
        glow_layer = np.zeros_like(frame, dtype=np.uint8)
        cv2.circle(glow_layer, self._pulse_at, r, c_scaled, 2)
        blurred = cv2.GaussianBlur(glow_layer, (21, 21), 0)
        cv2.addWeighted(frame, 1.0, blurred, 1.2, 0, frame)
        cv2.circle(frame, self._pulse_at, r, c_scaled, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    #  Swipe flash                                                         #
    # ------------------------------------------------------------------ #

    def _draw_swipe_flash(self, frame: np.ndarray, now: float) -> None:
        if now > self._swipe_flash_until:
            return
        h, w = frame.shape[:2]
        t = 1.0 - (self._swipe_flash_until - now) / 0.7
        alpha = max(0.0, 1.0 - t * 2)
        color = self._cfg.color_swipe
        text = self._swipe_text.upper()
        (tw, th), _ = cv2.getTextSize(text, self._font, 1.2, 2)
        tx, ty = (w - tw) // 2, h // 2
        overlay = frame.copy()
        cv2.putText(overlay, text, (tx, ty), self._font, 1.2, color, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    # ------------------------------------------------------------------ #
    #  Screenshot flash                                                    #
    # ------------------------------------------------------------------ #

    def _draw_screenshot_flash(self, frame: np.ndarray, now: float) -> None:
        if now > self._screenshot_flash_until:
            return
        t = 1.0 - (self._screenshot_flash_until - now) / 0.5
        alpha = max(0.0, 1.0 - t * 2)
        overlay = np.ones_like(frame, dtype=np.uint8) * 255
        cv2.addWeighted(overlay, alpha * 0.6, frame, 1.0, 0, frame)

    # ------------------------------------------------------------------ #
    #  Volume bar                                                          #
    # ------------------------------------------------------------------ #

    def _update_volume_slide(self, active: bool, level: float, now: float) -> None:
        self._vol_visible = active
        if active:
            self._vol_level = level
            self._vol_slide = min(1.0, self._vol_slide + 0.12)
        else:
            self._vol_slide = max(0.0, self._vol_slide - 0.08)

    def _draw_volume_bar(self, frame: np.ndarray) -> None:
        if self._vol_slide <= 0.01:
            return
        h, w = frame.shape[:2]
        bar_w = 28
        bar_h = int(h * 0.45)
        margin = 14

        # Slide in from right
        x2 = w - margin
        x1 = x2 - bar_w
        slide_offset = int((1.0 - self._vol_slide) * (bar_w + margin + 40))
        x1 += slide_offset
        x2 += slide_offset

        y1 = (h - bar_h) // 2
        y2 = y1 + bar_h

        color = self._cfg.color_volume
        fill_h = int(bar_h * self._vol_level)
        fill_y = y2 - fill_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 5, 25), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.rectangle(frame, (x1, fill_y), (x2, y2), color, -1)
        self._glow_rect(frame, (x1, fill_y), (x2, y2), color, blur=9)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        pct_text = f"{int(self._vol_level * 100)}%"
        (tw, _), _ = cv2.getTextSize(pct_text, self._font, 0.45, 1)
        cv2.putText(
            frame, pct_text, (x1 + (bar_w - tw) // 2, y1 - 8),
            self._font, 0.45, color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "VOL", (x1 + 2, y2 + 16),
            self._font, 0.38, color, 1, cv2.LINE_AA
        )

    # ------------------------------------------------------------------ #
    #  Disabled vignette                                                   #
    # ------------------------------------------------------------------ #

    def _draw_vignette(self, frame: np.ndarray) -> None:
        overlay = frame.copy()
        h, w = frame.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 60), -1)
        cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)

    # ------------------------------------------------------------------ #
    #  Glow helpers                                                        #
    # ------------------------------------------------------------------ #

    def _glow_rect(
        self,
        frame: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        color: tuple[int, int, int],
        blur: int = 11,
    ) -> None:
        if not self._cfg.glow_enabled:
            return
        layer = np.zeros_like(frame, dtype=np.uint8)
        cv2.rectangle(layer, pt1, pt2, color, 2)
        blurred = cv2.GaussianBlur(layer, (blur | 1, blur | 1), 0)
        cv2.addWeighted(frame, 1.0, blurred, 0.7, 0, frame)

    def _glow_circle(
        self,
        frame: np.ndarray,
        center: tuple[int, int],
        radius: int,
        color: tuple[int, int, int],
    ) -> None:
        if not self._cfg.glow_enabled:
            return
        layer = np.zeros_like(frame, dtype=np.uint8)
        cv2.circle(layer, center, radius, color, 2)
        blurred = cv2.GaussianBlur(layer, (19, 19), 0)
        cv2.addWeighted(frame, 1.0, blurred, 0.75, 0, frame)

    # ------------------------------------------------------------------ #
    #  Utilities                                                           #
    # ------------------------------------------------------------------ #

    def _gesture_color(self, gesture: Gesture) -> tuple[int, int, int]:
        mapping = {
            Gesture.PINCH:          self._cfg.color_pinch,
            Gesture.RIGHT_CLICK:    self._cfg.color_right_click,
            Gesture.VOLUME_CONTROL: self._cfg.color_volume,
            Gesture.SWIPE_LEFT:     self._cfg.color_swipe,
            Gesture.SWIPE_RIGHT:    self._cfg.color_swipe,
            Gesture.SWIPE_UP:       self._cfg.color_swipe,
        }
        return mapping.get(gesture, self._cfg.color_active)

    @staticmethod
    def _darken(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
        return tuple(int(c * factor) for c in color)

    def _update_fps(self) -> None:
        self._fps_count += 1
        now = time.monotonic()
        elapsed = now - self._fps_timer
        if elapsed >= 1.0:
            self._fps_display = self._fps_count / elapsed
            self._fps_count = 0
            self._fps_timer = now
