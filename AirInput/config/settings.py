from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)
_CONFIG_PATH = Path("config.json")


@dataclass
class CameraConfig:
    device_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30


@dataclass
class TrackingConfig:
    max_hands: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    model_complexity: int = 0


@dataclass
class KalmanConfig:
    process_noise: float = 8e-3
    measurement_noise: float = 8e-2
    error_covariance: float = 1.0
    velocity_weight: float = 0.3


@dataclass
class MouseConfig:
    smoothing_factor: float = 0.5
    active_zone_margin: float = 0.10
    click_cooldown_ms: int = 500
    right_click_cooldown_ms: int = 650
    dead_zone_px: int = 5
    use_kalman: bool = True
    # Pinch-drag: hold pinch this many ms to start drag instead of clicking
    drag_hold_ms: int = 500
    # Double-click: two pinches within this window (ms)
    double_click_ms: int = 380
    # Scroll inertia: velocity decay per frame (0=no inertia, 0.9=long glide)
    scroll_inertia: float = 0.78
    # Dwell click: point still for this long to auto-click
    dwell_enabled: bool = False
    dwell_ms: int = 1400
    dwell_dead_zone_px: int = 14


@dataclass
class ScrollConfig:
    speed: float = 6.0
    smooth_factor: float = 0.35


@dataclass
class VolumeConfig:
    enabled: bool = True
    spread_min: float = 0.04
    spread_max: float = 0.28
    smoothing: float = 0.15


@dataclass
class SwipeConfig:
    velocity_threshold: float = 0.020
    min_frames: int = 3
    max_frames: int = 18
    cooldown_ms: int = 900


@dataclass
class GestureConfig:
    # --- Vector-based thresholds (0–1 extension score) ---
    ext_threshold: float = 0.62   # score above = finger extended
    curl_threshold: float = 0.38  # score below = finger curled
    # --- Normalised pinch (fraction of hand size) ---
    pinch_norm: float = 0.19       # thumb-index pinch
    right_pinch_norm: float = 0.23 # thumb-middle pinch
    no_pinch_norm: float = 0.30    # minimum distance to count as "not pinching"
    victory_spread_norm: float = 0.09  # min index-middle spread for V shape
    # --- Palm open ---
    palm_open_threshold: float = 0.60
    # --- Confirmation / hysteresis ---
    confirm_frames: int = 4
    release_frames: int = 3
    # --- Swipe ---
    swipe: SwipeConfig = field(default_factory=SwipeConfig)
    # Legacy — kept so calibration.json round-trips cleanly
    pinch_threshold: float = 0.055


@dataclass
class CalibrationConfig:
    pinch_threshold: float = 0.05
    palm_open_threshold: float = 0.65
    calibrated: bool = False
    calibration_file: str = "calibration.json"


@dataclass
class OverlayConfig:
    show_landmarks: bool = True
    show_fps: bool = True
    show_gesture_label: bool = True
    show_cursor_dot: bool = True
    show_trail: bool = True
    trail_length: int = 20
    glow_enabled: bool = True
    window_title: str = "AirInput"
    color_active: Tuple[int, int, int] = (0, 255, 140)
    color_inactive: Tuple[int, int, int] = (80, 80, 255)
    color_pinch: Tuple[int, int, int] = (0, 220, 255)
    color_right_click: Tuple[int, int, int] = (255, 100, 0)
    color_volume: Tuple[int, int, int] = (180, 0, 255)
    color_skeleton: Tuple[int, int, int] = (0, 200, 120)
    color_swipe: Tuple[int, int, int] = (255, 220, 0)


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    mouse: MouseConfig = field(default_factory=MouseConfig)
    scroll: ScrollConfig = field(default_factory=ScrollConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    start_with_control_enabled: bool = False


def _load_config() -> AppConfig:
    cfg = AppConfig()
    if _CONFIG_PATH.exists():
        try:
            with _CONFIG_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            _apply_dict(cfg, data)
            logger.info("Config loaded from %s", _CONFIG_PATH)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Config load failed (%s) — using defaults.", e)
    return cfg


def _apply_dict(cfg: AppConfig, data: dict) -> None:
    for section_name, section_data in data.items():
        if not isinstance(section_data, dict):
            continue
        section = getattr(cfg, section_name, None)
        if section is None:
            continue
        for key, val in section_data.items():
            if not hasattr(section, key):
                continue
            existing = getattr(section, key)
            if isinstance(val, dict) and hasattr(existing, "__dataclass_fields__"):
                for k2, v2 in val.items():
                    if hasattr(existing, k2):
                        setattr(existing, k2, v2)
            else:
                if isinstance(existing, tuple) and isinstance(val, list):
                    val = tuple(val)
                setattr(section, key, val)


def save_config(cfg: AppConfig) -> None:
    try:
        with _CONFIG_PATH.open("w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)
        logger.debug("Config saved.")
    except OSError as e:
        logger.warning("Config save failed: %s", e)


CONFIG = _load_config()
