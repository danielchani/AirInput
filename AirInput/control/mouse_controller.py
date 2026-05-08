from __future__ import annotations

import logging
import time
import threading
from typing import Optional

import numpy as np
import pyautogui

from gestures.recognizer import GestureResult, Gesture
from config.settings import MouseConfig, KalmanConfig, ScrollConfig

logger = logging.getLogger(__name__)
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Kalman filter
# ─────────────────────────────────────────────────────────────────────────────

class KalmanCursor:
    def __init__(self, cfg: KalmanConfig):
        self._cfg = cfg
        dt = 1 / 30
        self.F = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], float)
        self.H = np.array([[1,0,0,0],[0,1,0,0]], float)
        q = cfg.process_noise
        self.Q = np.diag([q, q, q*10, q*10])
        r = cfg.measurement_noise
        self.R = np.diag([r, r])
        self.P = np.eye(4) * cfg.error_covariance
        self.x = np.zeros(4)
        self._ready = False

    def reset(self, px: float, py: float) -> None:
        self.x = np.array([px, py, 0.0, 0.0])
        self.P = np.eye(4) * self._cfg.error_covariance
        self._ready = True

    def update(self, mx: float, my: float) -> tuple[float, float]:
        if not self._ready:
            self.reset(mx, my)
            return mx, my
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        z = np.array([mx, my])
        inn = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x += K @ inn
        self.P = (np.eye(4) - K @ self.H) @ self.P
        vw = self._cfg.velocity_weight
        return float(self.x[0] + self.x[2] * vw), float(self.x[1] + self.x[3] * vw)


# ─────────────────────────────────────────────────────────────────────────────
# Volume (pycaw)
# ─────────────────────────────────────────────────────────────────────────────

class VolumeController:
    def __init__(self):
        self._vol = None
        self._ok = False
        self._lock = threading.Lock()
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            dev = AudioUtilities.GetSpeakers()
            iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._vol = cast(iface, POINTER(IAudioEndpointVolume))
            self._ok = True
            logger.info("Volume controller ready.")
        except Exception as e:
            logger.warning("Volume unavailable: %s", e)

    @property
    def available(self) -> bool:
        return self._ok

    def set(self, level: float) -> None:
        if not self._ok:
            return
        with self._lock:
            try:
                self._vol.SetMasterVolumeLevelScalar(max(0.0, min(1.0, level)), None)
            except Exception:
                pass

    def get(self) -> float:
        if not self._ok:
            return 0.5
        with self._lock:
            try:
                return float(self._vol.GetMasterVolumeLevelScalar())
            except Exception:
                return 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Mouse controller
# ─────────────────────────────────────────────────────────────────────────────

class MouseController:
    def __init__(self, mouse_cfg: MouseConfig, kalman_cfg: KalmanConfig, scroll_cfg: ScrollConfig):
        self._cfg = mouse_cfg
        self._scr_cfg = scroll_cfg
        self._sw, self._sh = pyautogui.size()

        self._kalman = KalmanCursor(kalman_cfg)
        self._sx = float(self._sw / 2)
        self._sy = float(self._sh / 2)

        # --- Click timing ---
        self._last_click_t: float = 0.0
        self._last_rclick_t: float = 0.0

        # --- Pinch drag ---
        # Pinch hold → drag instead of click
        self._pinch_start_t: Optional[float] = None   # when PINCH first confirmed
        self._dragging: bool = False
        self._drag_committed: bool = False             # drag mouseDown issued

        # --- Scroll inertia ---
        self._scroll_vel: float = 0.0
        self._scroll_acc: float = 0.0
        self._prev_was_victory: bool = False

        # --- Dwell click ---
        self._dwell_pos: Optional[tuple[int, int]] = None
        self._dwell_start: float = 0.0
        self._dwell_fired: bool = False

        # --- Volume ---
        self._vol_ctrl = VolumeController()
        self._vol_smooth: float = self._vol_ctrl.get()

        self.control_enabled: bool = False
        self.stats: dict[str, int] = {
            "clicks": 0, "right_clicks": 0, "double_clicks": 0,
            "scrolls": 0, "screenshots": 0, "swipes": 0, "drags": 0,
        }

        logger.info("MouseController ready — %dx%d", self._sw, self._sh)

    # ── Main entry ───────────────────────────────────────────────────────── #

    def process(self, result: GestureResult) -> None:
        g = result.gesture

        # Open palm disables control regardless of state
        if g == Gesture.OPEN_PALM:
            if self.control_enabled:
                self._abort_drag()
                self.control_enabled = False
                logger.info("Control DISABLED (open palm).")
            return

        if not self.control_enabled:
            if g != Gesture.NONE:
                self._reset_pinch_state()
            return

        self._dispatch(result)

        # Scroll inertia: apply decaying velocity when not in VICTORY
        if g != Gesture.VICTORY:
            if self._prev_was_victory and abs(self._scroll_vel) > 0.2:
                pass  # let it decay below
            if abs(self._scroll_vel) > 0.2:
                pyautogui.scroll(int(self._scroll_vel))
                self._scroll_vel *= self._cfg.scroll_inertia
            else:
                self._scroll_vel = 0.0
        self._prev_was_victory = (g == Gesture.VICTORY)

    def _dispatch(self, result: GestureResult) -> None:
        g = result.gesture

        # Move cursor for any gesture that has a cursor position
        if result.cursor_position is not None and g in (
            Gesture.POINTING, Gesture.PINCH, Gesture.RIGHT_CLICK,
            Gesture.FIST, Gesture.VICTORY,
        ):
            sx, sy = self._to_screen(result.cursor_position)
            self._move(sx, sy)

        if g == Gesture.PINCH:
            self._handle_pinch()

        elif g == Gesture.RIGHT_CLICK:
            self._reset_pinch_state()
            self._try_right_click()

        elif g == Gesture.FIST:
            self._reset_pinch_state()
            self._handle_fist_drag()

        elif g == Gesture.VICTORY:
            self._reset_pinch_state()
            self._handle_scroll(result.scroll_delta)

        elif g == Gesture.POINTING:
            self._on_not_pinch()
            self._handle_dwell()

        elif g == Gesture.THUMBS_UP:
            self._reset_pinch_state()
            self._tap("enter")

        elif g == Gesture.ROCK_ON:
            self._reset_pinch_state()
            pyautogui.press("playpause")

        elif g == Gesture.THREE_FINGERS:
            self._reset_pinch_state()
            self._tap("win+tab")

        elif g == Gesture.SWIPE_LEFT:
            self._reset_pinch_state()
            pyautogui.hotkey("alt", "left")
            self.stats["swipes"] += 1

        elif g == Gesture.SWIPE_RIGHT:
            self._reset_pinch_state()
            pyautogui.hotkey("alt", "right")
            self.stats["swipes"] += 1

        elif g == Gesture.SWIPE_UP:
            self._reset_pinch_state()
            pyautogui.hotkey("win", "d")
            self.stats["swipes"] += 1

        elif g == Gesture.VOLUME_CONTROL:
            self._reset_pinch_state()
            if result.volume_level is not None:
                self._vol_smooth = 0.15 * result.volume_level + 0.85 * self._vol_smooth
                self._vol_ctrl.set(self._vol_smooth)

        elif g == Gesture.SCREENSHOT:
            self._reset_pinch_state()
            self._take_screenshot()

        else:
            self._on_not_pinch()

    # ── Coordinate mapping ────────────────────────────────────────────────── #

    def _to_screen(self, norm: tuple) -> tuple[int, int]:
        m = self._cfg.active_zone_margin
        nx = max(0.0, min(1.0, (norm[0] - m) / (1.0 - 2 * m)))
        ny = max(0.0, min(1.0, (norm[1] - m) / (1.0 - 2 * m)))
        return int(nx * self._sw), int(ny * self._sh)

    def _move(self, tx: int, ty: int) -> None:
        if self._cfg.use_kalman:
            px, py = self._kalman.update(float(tx), float(ty))
        else:
            a = self._cfg.smoothing_factor
            self._sx = a * tx + (1 - a) * self._sx
            self._sy = a * ty + (1 - a) * self._sy
            px, py = self._sx, self._sy

        # Dead zone — prevents cursor jitter while holding still
        if (abs(px - self._sx) < self._cfg.dead_zone_px
                and abs(py - self._sy) < self._cfg.dead_zone_px
                and not self._dragging):
            return

        self._sx, self._sy = px, py
        pyautogui.moveTo(int(px), int(py))

    # ── Pinch drag / click ────────────────────────────────────────────────── #

    def _handle_pinch(self) -> None:
        now = time.monotonic()

        if self._pinch_start_t is None:
            # Pinch just started
            self._pinch_start_t = now
            self._drag_committed = False
            return

        held_ms = (now - self._pinch_start_t) * 1000

        if held_ms >= self._cfg.drag_hold_ms and not self._drag_committed:
            # Long hold → start drag
            pyautogui.mouseDown()
            self._drag_committed = True
            self._dragging = True
            self.stats["drags"] += 1
            logger.info("Drag START")

    def _on_not_pinch(self) -> None:
        """Called when PINCH has just ended (any non-pinch gesture)."""
        if self._pinch_start_t is None:
            return
        now = time.monotonic()
        held_ms = (now - self._pinch_start_t) * 1000

        if self._drag_committed:
            # Was dragging — release
            pyautogui.mouseUp()
            self._dragging = False
            logger.info("Drag END")
        elif held_ms < self._cfg.drag_hold_ms:
            # Short tap → click (or double-click)
            self._fire_click(now)

        self._reset_pinch_state()

    def _reset_pinch_state(self) -> None:
        if self._drag_committed and self._dragging:
            pyautogui.mouseUp()
            self._dragging = False
        self._pinch_start_t = None
        self._drag_committed = False

    def _fire_click(self, now: float) -> None:
        elapsed_since_last = (now - self._last_click_t) * 1000
        cooldown = self._cfg.click_cooldown_ms

        if elapsed_since_last < cooldown:
            return  # still in cooldown

        if elapsed_since_last < self._cfg.double_click_ms and self._last_click_t > 0:
            pyautogui.doubleClick()
            self.stats["double_clicks"] += 1
            self._last_click_t = 0.0   # reset so next tap is fresh
            logger.debug("Double click")
        else:
            pyautogui.click()
            self.stats["clicks"] += 1
            self._last_click_t = now
            logger.debug("Left click")

    def _try_right_click(self) -> None:
        now = time.monotonic()
        if (now - self._last_rclick_t) * 1000 >= self._cfg.right_click_cooldown_ms:
            pyautogui.rightClick()
            self._last_rclick_t = now
            self.stats["right_clicks"] += 1
            logger.debug("Right click")

    def _abort_drag(self) -> None:
        if self._dragging:
            pyautogui.mouseUp()
            self._dragging = False
        self._pinch_start_t = None
        self._drag_committed = False

    # ── Fist drag (explicit mouse-down hold) ──────────────────────────────── #

    def _handle_fist_drag(self) -> None:
        if not self._dragging:
            pyautogui.mouseDown()
            self._dragging = True
            logger.info("Fist drag START")

    # ── Scroll with inertia ───────────────────────────────────────────────── #

    def _handle_scroll(self, delta: float) -> None:
        self._scroll_acc += delta * self._scr_cfg.speed * self._scr_cfg.smooth_factor
        clicks = int(self._scroll_acc)
        if clicks:
            pyautogui.scroll(clicks)
            self._scroll_acc -= clicks
            self.stats["scrolls"] += abs(clicks)
            self._scroll_vel = delta * 0.4  # seed inertia

    # ── Dwell click ───────────────────────────────────────────────────────── #

    def _handle_dwell(self) -> None:
        if not self._cfg.dwell_enabled:
            return
        now = time.monotonic()
        pos = (int(self._sx), int(self._sy))
        dz = self._cfg.dwell_dead_zone_px

        if self._dwell_pos is None:
            self._dwell_pos = pos
            self._dwell_start = now
            self._dwell_fired = False
            return

        dx = abs(pos[0] - self._dwell_pos[0])
        dy = abs(pos[1] - self._dwell_pos[1])
        if dx > dz or dy > dz:
            # Moved — reset dwell
            self._dwell_pos = pos
            self._dwell_start = now
            self._dwell_fired = False
            return

        if not self._dwell_fired:
            elapsed_ms = (now - self._dwell_start) * 1000
            if elapsed_ms >= self._cfg.dwell_ms:
                pyautogui.click()
                self.stats["clicks"] += 1
                self._dwell_fired = True
                logger.debug("Dwell click")

    # ── Screenshot ───────────────────────────────────────────────────────── #

    def _take_screenshot(self) -> None:
        now = time.monotonic()
        if not hasattr(self, "_last_ss") or now - self._last_ss > 2.0:
            import datetime
            from pathlib import Path
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            p = Path("screenshots") / f"airinput_{ts}.png"
            p.parent.mkdir(exist_ok=True)
            pyautogui.screenshot(str(p))
            self._last_ss = now
            self.stats["screenshots"] += 1
            logger.info("Screenshot: %s", p)

    # ── Misc ─────────────────────────────────────────────────────────────── #

    def _tap(self, hotkey: str) -> None:
        parts = hotkey.split("+")
        pyautogui.hotkey(*parts) if len(parts) > 1 else pyautogui.press(parts[0])

    def toggle_control(self) -> bool:
        self.control_enabled = not self.control_enabled
        if not self.control_enabled:
            self._abort_drag()
        logger.info("Control → %s", "ON" if self.control_enabled else "OFF")
        return self.control_enabled

    def reset_smoothing(self) -> None:
        cx, cy = pyautogui.position()
        self._sx, self._sy = float(cx), float(cy)
        self._kalman.reset(float(cx), float(cy))
        logger.info("Smoothing reset.")

    @property
    def volume_level(self) -> float:
        return self._vol_smooth

    @property
    def volume_available(self) -> bool:
        return self._vol_ctrl.available

    @property
    def is_dragging(self) -> bool:
        return self._dragging
