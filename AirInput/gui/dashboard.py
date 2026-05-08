from __future__ import annotations

import threading
import time
import queue
import logging
import math
from typing import Optional, Callable

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import cv2

from config.settings import CONFIG, save_config
from gestures.recognizer import Gesture, GestureResult

logger = logging.getLogger(__name__)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

# ── Palette ──────────────────────────────────────────────────────────────── #
_BG       = "#080810"
_PANEL    = "#0E0E1C"
_PANEL2   = "#141428"
_BORDER   = "#1E1E3A"
_ACCENT   = "#00FF8C"
_ACCENT2  = "#00D4FF"
_ACCENT3  = "#B400FF"
_TEXT     = "#D8D8F0"
_DIM      = "#50506A"
_RED      = "#FF3060"
_ORANGE   = "#FF6820"
_YELLOW   = "#FFD700"

_GESTURE_ICON: dict[Gesture, str] = {
    Gesture.NONE:           "·",
    Gesture.POINTING:       "☝",
    Gesture.PINCH:          "🤏",
    Gesture.RIGHT_CLICK:    "✌",
    Gesture.OPEN_PALM:      "✋",
    Gesture.FIST:           "✊",
    Gesture.VICTORY:        "🤙",
    Gesture.THUMBS_UP:      "👍",
    Gesture.ROCK_ON:        "🤘",
    Gesture.THREE_FINGERS:  "3",
    Gesture.SWIPE_LEFT:     "←",
    Gesture.SWIPE_RIGHT:    "→",
    Gesture.SWIPE_UP:       "↑",
    Gesture.VOLUME_CONTROL: "🔊",
    Gesture.SCREENSHOT:     "📷",
}

_GESTURE_LABEL: dict[Gesture, str] = {
    Gesture.NONE:           "Waiting…",
    Gesture.POINTING:       "Move Cursor",
    Gesture.PINCH:          "Click  /  Hold = Drag",
    Gesture.RIGHT_CLICK:    "Right Click",
    Gesture.OPEN_PALM:      "Disable Control",
    Gesture.FIST:           "Drag Mode",
    Gesture.VICTORY:        "Scroll",
    Gesture.THUMBS_UP:      "Confirm / Enter",
    Gesture.ROCK_ON:        "Play / Pause",
    Gesture.THREE_FINGERS:  "Task View",
    Gesture.SWIPE_LEFT:     "Browser Back",
    Gesture.SWIPE_RIGHT:    "Browser Forward",
    Gesture.SWIPE_UP:       "Show Desktop",
    Gesture.VOLUME_CONTROL: "Volume Control",
    Gesture.SCREENSHOT:     "Screenshot",
}

_GESTURE_COLOR: dict[Gesture, str] = {
    Gesture.POINTING:       _ACCENT,
    Gesture.PINCH:          _ACCENT2,
    Gesture.RIGHT_CLICK:    _ORANGE,
    Gesture.OPEN_PALM:      _RED,
    Gesture.FIST:           _YELLOW,
    Gesture.VICTORY:        _ACCENT2,
    Gesture.THUMBS_UP:      _ACCENT,
    Gesture.ROCK_ON:        _ACCENT3,
    Gesture.THREE_FINGERS:  _ACCENT,
    Gesture.SWIPE_LEFT:     _YELLOW,
    Gesture.SWIPE_RIGHT:    _YELLOW,
    Gesture.SWIPE_UP:       _YELLOW,
    Gesture.VOLUME_CONTROL: _ACCENT3,
    Gesture.SCREENSHOT:     _ACCENT2,
}

_GESTURE_LIBRARY = [
    (Gesture.POINTING,       "☝",  "Move Cursor",        "Extend index finger"),
    (Gesture.PINCH,          "🤏", "Left Click / Drag",  "Tap thumb + index  |  Hold = drag"),
    (Gesture.RIGHT_CLICK,    "✌",  "Right Click",        "Extend index, curl middle to thumb"),
    (Gesture.OPEN_PALM,      "✋", "Disable Control",    "Open all fingers wide"),
    (Gesture.FIST,           "✊", "Drag Mode",          "Curl all fingers into fist"),
    (Gesture.VICTORY,        "✌",  "Scroll",             "Index + middle up, spread fingers"),
    (Gesture.THUMBS_UP,      "👍", "Enter / Confirm",    "Thumb up, all others curled"),
    (Gesture.ROCK_ON,        "🤘", "Play / Pause",       "Index + pinky up"),
    (Gesture.THREE_FINGERS,  "3",  "Task View",          "Index + middle + ring up"),
    (Gesture.SWIPE_LEFT,     "←",  "Browser Back",       "Swipe hand left quickly"),
    (Gesture.SWIPE_RIGHT,    "→",  "Browser Forward",    "Swipe hand right quickly"),
    (Gesture.SWIPE_UP,       "↑",  "Show Desktop",       "Swipe hand upward quickly"),
    (Gesture.VOLUME_CONTROL, "🔊", "Volume",             "One palm open + other hand pinch"),
    (Gesture.SCREENSHOT,     "📷", "Screenshot",         "Both palms open simultaneously"),
]


# ── Shared state ─────────────────────────────────────────────────────────── #

class DashboardState:
    def __init__(self):
        self._lock = threading.Lock()
        self.gesture: Gesture = Gesture.NONE
        self.fps: float = 0.0
        self.control_enabled: bool = False
        self.hand_count: int = 0
        self.volume: float = 0.5
        self.volume_available: bool = False
        self.is_dragging: bool = False
        self.stats: dict[str, int] = {
            "clicks": 0, "right_clicks": 0, "double_clicks": 0,
            "scrolls": 0, "screenshots": 0, "swipes": 0, "drags": 0,
        }
        self.session_start: float = time.monotonic()
        self.frame_queue: queue.Queue = queue.Queue(maxsize=2)

        self.on_toggle_control: Optional[Callable] = None
        self.on_reset_smoothing: Optional[Callable] = None
        self.on_quit: Optional[Callable] = None

    def update(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "gesture": self.gesture,
                "fps": self.fps,
                "control_enabled": self.control_enabled,
                "hand_count": self.hand_count,
                "volume": self.volume,
                "volume_available": self.volume_available,
                "is_dragging": self.is_dragging,
                "stats": dict(self.stats),
                "session_start": self.session_start,
            }


# ── Dashboard window ─────────────────────────────────────────────────────── #

class Dashboard(ctk.CTk):
    _W = 460
    _H = 740

    def __init__(self, state: DashboardState):
        super().__init__()
        self._state = state
        self._alive = True
        self._pulse_t = 0.0

        self.title("AirInput")
        self.geometry(f"{self._W}x{self._H}+40+40")
        self.minsize(self._W, self._H)
        self.resizable(True, True)
        self.configure(fg_color=_BG)
        self.protocol("WM_DELETE_WINDOW", self._close)

        self._build()
        self._tick()

    # ── Layout ───────────────────────────────────────────────────────────── #

    def _build(self) -> None:
        self._build_header()
        self._build_preview()
        self._build_status_row()
        self._build_gesture_badge()
        self._build_tabs()
        self._build_footer()

    def _build_header(self) -> None:
        hdr = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=0, height=50)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        ctk.CTkLabel(
            hdr, text="AIR", font=("Consolas", 20, "bold"), text_color=_ACCENT,
        ).place(x=14, y=13)
        ctk.CTkLabel(
            hdr, text="INPUT", font=("Consolas", 20, "bold"), text_color=_TEXT,
        ).place(x=63, y=13)
        ctk.CTkLabel(
            hdr, text="Hand Gesture Control",
            font=("Consolas", 8), text_color=_DIM,
        ).place(x=14, y=36)

        self._hdr_dot = ctk.CTkLabel(hdr, text="⬤", font=("Consolas", 15), text_color=_RED)
        self._hdr_dot.place(x=self._W - 38, y=16)
        self._hdr_status = ctk.CTkLabel(hdr, text="OFF", font=("Consolas", 9), text_color=_DIM)
        self._hdr_status.place(x=self._W - 42, y=36)

    def _build_preview(self) -> None:
        outer = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=8, height=160)
        outer.pack(fill="x", padx=12, pady=(8, 4))
        outer.pack_propagate(False)

        self._preview_lbl = ctk.CTkLabel(outer, text="", image=None)
        self._preview_lbl.pack(expand=True, fill="both", padx=3, pady=3)

        self._no_feed = ctk.CTkLabel(
            outer, text="[ CAMERA INITIALIZING ]",
            font=("Consolas", 10), text_color=_DIM,
        )
        self._no_feed.place(relx=0.5, rely=0.5, anchor="center")

    def _build_status_row(self) -> None:
        row = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=8, height=56)
        row.pack(fill="x", padx=12, pady=(0, 4))
        row.pack_propagate(False)

        fps_f = ctk.CTkFrame(row, fg_color=_PANEL2, corner_radius=6, width=88, height=38)
        fps_f.place(x=8, y=9)
        ctk.CTkLabel(fps_f, text="FPS", font=("Consolas", 8), text_color=_DIM).place(x=7, y=4)
        self._fps_val = ctk.CTkLabel(fps_f, text="--", font=("Consolas", 16, "bold"), text_color=_ACCENT)
        self._fps_val.place(x=7, y=18)

        hand_f = ctk.CTkFrame(row, fg_color=_PANEL2, corner_radius=6, width=88, height=38)
        hand_f.place(x=104, y=9)
        ctk.CTkLabel(hand_f, text="HANDS", font=("Consolas", 8), text_color=_DIM).place(x=7, y=4)
        self._hands_val = ctk.CTkLabel(hand_f, text="0", font=("Consolas", 16, "bold"), text_color=_ACCENT2)
        self._hands_val.place(x=7, y=18)

        vol_f = ctk.CTkFrame(row, fg_color=_PANEL2, corner_radius=6, width=218, height=38)
        vol_f.place(x=200, y=9)
        ctk.CTkLabel(vol_f, text="VOLUME", font=("Consolas", 8), text_color=_DIM).place(x=7, y=4)
        self._vol_bar = ctk.CTkProgressBar(
            vol_f, width=190, height=8,
            fg_color=_BORDER, progress_color=_ACCENT3, corner_radius=3,
        )
        self._vol_bar.set(0.5)
        self._vol_bar.place(x=7, y=24)

    def _build_gesture_badge(self) -> None:
        badge = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=8, height=68)
        badge.pack(fill="x", padx=12, pady=(0, 4))
        badge.pack_propagate(False)

        self._badge_icon = ctk.CTkLabel(
            badge, text="·", font=("Segoe UI Emoji", 28), text_color=_ACCENT,
        )
        self._badge_icon.place(x=10, y=10)

        self._badge_name = ctk.CTkLabel(
            badge, text="No Gesture", font=("Consolas", 13, "bold"), text_color=_TEXT,
        )
        self._badge_name.place(x=56, y=8)

        self._badge_desc = ctk.CTkLabel(
            badge, text="Waiting for hand…", font=("Consolas", 10), text_color=_DIM,
        )
        self._badge_desc.place(x=56, y=30)

        self._badge_bar = ctk.CTkProgressBar(
            badge, width=self._W - 90, height=5,
            fg_color=_BORDER, progress_color=_ACCENT, corner_radius=3,
        )
        self._badge_bar.set(0)
        self._badge_bar.place(x=56, y=54)

        self._drag_lbl = ctk.CTkLabel(
            badge, text="⟳ DRAG", font=("Consolas", 9, "bold"), text_color=_YELLOW,
        )

    def _build_tabs(self) -> None:
        tabs = ctk.CTkTabview(
            self,
            fg_color=_PANEL,
            segmented_button_fg_color=_PANEL2,
            segmented_button_selected_color=_ACCENT,
            segmented_button_selected_hover_color=_ACCENT2,
            segmented_button_unselected_color=_PANEL2,
            segmented_button_unselected_hover_color=_BORDER,
            text_color=_TEXT,
            text_color_disabled=_DIM,
            corner_radius=8,
        )
        tabs.pack(fill="both", expand=True, padx=12, pady=(0, 4))
        tabs.add("Gestures")
        tabs.add("Settings")
        tabs.add("Stats")

        self._build_gestures_tab(tabs.tab("Gestures"))
        self._build_settings_tab(tabs.tab("Settings"))
        self._build_stats_tab(tabs.tab("Stats"))

    def _build_gestures_tab(self, parent) -> None:
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", scrollbar_button_color=_BORDER)
        scroll.pack(fill="both", expand=True)

        for gesture, icon, name, desc in _GESTURE_LIBRARY:
            color = _GESTURE_COLOR.get(gesture, _ACCENT)
            row = ctk.CTkFrame(scroll, fg_color=_PANEL2, corner_radius=8, height=50)
            row.pack(fill="x", pady=2)
            row.pack_propagate(False)

            # Color accent bar on left
            bar = ctk.CTkFrame(row, fg_color=color, corner_radius=4, width=3, height=34)
            bar.place(x=6, y=8)

            ctk.CTkLabel(
                row, text=icon, font=("Segoe UI Emoji", 18), text_color=color, width=32,
            ).place(x=16, y=14)

            ctk.CTkLabel(
                row, text=name, font=("Consolas", 11, "bold"), text_color=_TEXT,
            ).place(x=54, y=8)

            ctk.CTkLabel(
                row, text=desc, font=("Consolas", 9), text_color=_DIM,
            ).place(x=54, y=28)

    def _build_settings_tab(self, parent) -> None:
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", scrollbar_button_color=_BORDER)
        scroll.pack(fill="both", expand=True)

        def label(text):
            ctk.CTkLabel(scroll, text=text, font=("Consolas", 10), text_color=_DIM, anchor="w").pack(
                fill="x", padx=10, pady=(10, 2)
            )

        def slider(lo, hi, init, cmd, color=_ACCENT) -> ctk.CTkSlider:
            s = ctk.CTkSlider(
                scroll, from_=lo, to=hi,
                fg_color=_PANEL2, progress_color=color,
                button_color=color, button_hover_color=_ACCENT2,
                command=cmd,
            )
            s.set(init)
            s.pack(fill="x", padx=10, pady=(0, 4))
            return s

        def toggle(text, init, cmd) -> ctk.CTkSwitch:
            sw = ctk.CTkSwitch(
                scroll, text=text, font=("Consolas", 11), text_color=_TEXT,
                fg_color=_BORDER, progress_color=_ACCENT,
                command=cmd,
            )
            if init:
                sw.select()
            sw.pack(anchor="w", padx=10, pady=4)
            return sw

        label("Kalman velocity weight  (lower = smoother, higher = faster)")
        slider(0.0, 0.8, CONFIG.kalman.velocity_weight,
               lambda v: setattr(CONFIG.kalman, "velocity_weight", v))

        label("Scroll speed")
        slider(1.0, 20.0, CONFIG.scroll.speed,
               lambda v: setattr(CONFIG.scroll, "speed", v), _ACCENT2)

        label("Pinch sensitivity  (lower = easier to trigger)")
        slider(0.10, 0.35, CONFIG.gesture.pinch_norm,
               lambda v: setattr(CONFIG.gesture, "pinch_norm", v), _ACCENT3)

        label("Active zone margin  (higher = larger reachable area)")
        slider(0.0, 0.25, CONFIG.mouse.active_zone_margin,
               lambda v: setattr(CONFIG.mouse, "active_zone_margin", v))

        label("Click cooldown  (ms)")
        slider(150.0, 1000.0, CONFIG.mouse.click_cooldown_ms,
               lambda v: setattr(CONFIG.mouse, "click_cooldown_ms", int(v)))

        label("Drag hold time  (ms — hold pinch this long to drag)")
        slider(200.0, 1200.0, CONFIG.mouse.drag_hold_ms,
               lambda v: setattr(CONFIG.mouse, "drag_hold_ms", int(v)), _YELLOW)

        ctk.CTkFrame(scroll, fg_color=_BORDER, height=1).pack(fill="x", padx=10, pady=10)

        toggle("Kalman filter smoothing", CONFIG.mouse.use_kalman,
               lambda: setattr(CONFIG.mouse, "use_kalman", not CONFIG.mouse.use_kalman))

        toggle("Neon glow effects", CONFIG.overlay.glow_enabled,
               lambda: setattr(CONFIG.overlay, "glow_enabled", not CONFIG.overlay.glow_enabled))

        toggle("Dwell click  (point still to auto-click)", CONFIG.mouse.dwell_enabled,
               lambda: setattr(CONFIG.mouse, "dwell_enabled", not CONFIG.mouse.dwell_enabled))

        ctk.CTkFrame(scroll, fg_color=_BORDER, height=1).pack(fill="x", padx=10, pady=10)

        ctk.CTkButton(
            scroll, text="SAVE  CONFIG",
            font=("Consolas", 12, "bold"),
            fg_color=_PANEL2, hover_color=_BORDER,
            border_color=_ACCENT, border_width=1, text_color=_ACCENT,
            height=36, command=lambda: save_config(CONFIG),
        ).pack(fill="x", padx=10, pady=(0, 12))

    def _build_stats_tab(self, parent) -> None:
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="both", expand=True, padx=4, pady=4)

        self._session_lbl = ctk.CTkLabel(
            f, text="Session: 0:00", font=("Consolas", 11), text_color=_DIM, anchor="w"
        )
        self._session_lbl.pack(fill="x", padx=6, pady=(4, 8))

        stat_defs = [
            ("clicks",       "Left Clicks",    _ACCENT),
            ("right_clicks", "Right Clicks",   _ORANGE),
            ("double_clicks","Double Clicks",   _ACCENT2),
            ("drags",        "Drags",           _YELLOW),
            ("scrolls",      "Scroll Events",  _ACCENT2),
            ("screenshots",  "Screenshots",    _ACCENT3),
            ("swipes",       "Swipes",         _YELLOW),
        ]
        self._stat_vals: dict[str, ctk.CTkLabel] = {}
        for key, label, color in stat_defs:
            row = ctk.CTkFrame(f, fg_color=_PANEL2, corner_radius=8, height=40)
            row.pack(fill="x", pady=2)
            row.pack_propagate(False)

            # Accent bar
            ctk.CTkFrame(row, fg_color=color, corner_radius=3, width=3, height=26).place(x=6, y=7)
            ctk.CTkLabel(row, text=label, font=("Consolas", 11), text_color=_TEXT).place(x=16, y=11)
            lbl = ctk.CTkLabel(row, text="0", font=("Consolas", 16, "bold"), text_color=color)
            lbl.place(relx=0.82, rely=0.5, anchor="center")
            self._stat_vals[key] = lbl

    def _build_footer(self) -> None:
        foot = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=0, height=54)
        foot.pack(fill="x", side="bottom")
        foot.pack_propagate(False)

        self._enable_btn = ctk.CTkButton(
            foot, text="ENABLE",
            font=("Consolas", 12, "bold"),
            fg_color="#081808", hover_color="#0F2A0F",
            border_color=_ACCENT, border_width=2, text_color=_ACCENT,
            width=128, height=36,
            command=self._toggle,
        )
        self._enable_btn.place(x=10, y=9)

        ctk.CTkButton(
            foot, text="RESET",
            font=("Consolas", 10),
            fg_color=_PANEL2, hover_color=_BORDER,
            border_color=_ACCENT2, border_width=1, text_color=_ACCENT2,
            width=78, height=36,
            command=lambda: self._state.on_reset_smoothing and self._state.on_reset_smoothing(),
        ).place(x=146, y=9)

        ctk.CTkButton(
            foot, text="CALIBRATE",
            font=("Consolas", 10),
            fg_color=_PANEL2, hover_color=_BORDER,
            border_color=_YELLOW, border_width=1, text_color=_YELLOW,
            width=96, height=36,
            command=self._on_calibrate,
        ).place(x=232, y=9)

        ctk.CTkButton(
            foot, text="QUIT",
            font=("Consolas", 10),
            fg_color="#180808", hover_color="#2A0F0F",
            border_color=_RED, border_width=1, text_color=_RED,
            width=68, height=36,
            command=self._close,
        ).place(x=336, y=9)

    # ── Refresh loop ─────────────────────────────────────────────────────── #

    def _tick(self) -> None:
        if not self._alive:
            return
        self._refresh()
        self.after(55, self._tick)

    def _refresh(self) -> None:
        snap = self._state.snapshot()
        g: Gesture = snap["gesture"]
        enabled: bool = snap["control_enabled"]
        now = time.monotonic()

        # Header dot (pulsing)
        self._pulse_t += 0.12
        pulse = 0.6 + 0.4 * math.sin(self._pulse_t)
        if enabled:
            r = int(0 + 0 * pulse)
            gv = int(200 + 55 * pulse)
            bv = int(100 + 40 * pulse)
            dot_color = f"#{r:02x}{gv:02x}{bv:02x}"
        else:
            r = int(180 + 75 * pulse)
            dot_color = f"#{r:02x}2040"
        self._hdr_dot.configure(text_color=dot_color)
        self._hdr_status.configure(text="ON " if enabled else "OFF", text_color=dot_color)

        # Status row
        fps = snap["fps"]
        fps_color = _ACCENT if fps >= 25 else _ACCENT2 if fps >= 15 else _RED
        self._fps_val.configure(text=f"{fps:.0f}", text_color=fps_color)
        self._hands_val.configure(text=str(snap["hand_count"]))
        self._vol_bar.set(snap["volume"])

        # Gesture badge
        icon = _GESTURE_ICON.get(g, "?")
        name = g.name.replace("_", " ").title()
        desc = _GESTURE_LABEL.get(g, "")
        color = _GESTURE_COLOR.get(g, _ACCENT)
        active = g != Gesture.NONE
        self._badge_icon.configure(text=icon, text_color=color)
        self._badge_name.configure(text=name, text_color=color if active else _DIM)
        self._badge_desc.configure(text=desc)
        self._badge_bar.configure(progress_color=color)
        self._badge_bar.set(1.0 if active else 0.0)

        # Drag indicator
        if snap["is_dragging"]:
            self._drag_lbl.place(x=self._W - 86, y=48)
        else:
            self._drag_lbl.place_forget()

        # Enable button
        if enabled:
            self._enable_btn.configure(
                text="DISABLE",
                border_color=_RED, text_color=_RED,
                fg_color="#180808", hover_color="#2A0F0F",
            )
        else:
            self._enable_btn.configure(
                text="ENABLE",
                border_color=_ACCENT, text_color=_ACCENT,
                fg_color="#081808", hover_color="#0F2A0F",
            )

        # Stats
        stats = snap["stats"]
        for k, lbl in self._stat_vals.items():
            lbl.configure(text=str(stats.get(k, 0)))

        elapsed = int(now - snap["session_start"])
        h, rem = divmod(elapsed, 3600)
        m, s = divmod(rem, 60)
        ts = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        self._session_lbl.configure(text=f"Session:  {ts}")

        # Camera preview
        try:
            frame = self._state.frame_queue.get_nowait()
            self._update_preview(frame)
            self._no_feed.place_forget()
        except queue.Empty:
            pass

    def _update_preview(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        target_w, target_h = self._W - 30, 152
        scale = min(target_w / w, target_h / h)
        nw, nh = int(w * scale), int(h * scale)
        small = cv2.resize(frame, (nw, nh))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ctk.CTkImage(light_image=img, dark_image=img, size=(nw, nh))
        self._preview_lbl.configure(image=photo)
        self._preview_lbl.image = photo

    # ── Callbacks ────────────────────────────────────────────────────────── #

    def _toggle(self) -> None:
        if self._state.on_toggle_control:
            self._state.on_toggle_control()

    def _on_calibrate(self) -> None:
        logger.info("Calibrate button pressed — press C in the camera window.")

    def _close(self) -> None:
        self._alive = False
        if self._state.on_quit:
            self._state.on_quit()
        self.destroy()


def run_dashboard(state: DashboardState) -> None:
    Dashboard(state).mainloop()
