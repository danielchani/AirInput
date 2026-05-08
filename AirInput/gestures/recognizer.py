from __future__ import annotations

import math
import logging
import time
from dataclasses import dataclass
from enum import Enum, auto
from collections import deque
from typing import Optional

from core.hand_tracker import (
    HandLandmarks,
    WRIST,
    THUMB_TIP, THUMB_MCP, THUMB_CMC,
    INDEX_TIP,  INDEX_MCP,
    MIDDLE_TIP, MIDDLE_MCP,
    RING_TIP,   RING_MCP,
    PINKY_TIP,  PINKY_MCP,
)
from config.settings import GestureConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Primitives
# ─────────────────────────────────────────────────────────────────────────────

def _vec(a: tuple, b: tuple) -> tuple:
    return (b[0] - a[0], b[1] - a[1])

def _dot(u: tuple, v: tuple) -> float:
    return u[0] * v[0] + u[1] * v[1]

def _norm(v: tuple) -> float:
    return math.hypot(v[0], v[1])

def _dist(a: tuple, b: tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ext_score(lm: HandLandmarks, base: int, mcp: int, tip: int) -> float:
    """
    Finger extension score: 1.0 = fully extended, 0.0 = fully curled.

    Computed as the normalised dot product between:
      v_palm  = vector from base landmark → MCP  (palm/knuckle direction)
      v_finger = vector from MCP → TIP            (finger direction)

    When these vectors point the same way the finger is extended (dot ≈ 1).
    When they point opposite ways the finger is curled (dot ≈ −1).

    Works at any hand orientation because it measures relative to the palm,
    not relative to the camera frame's Y axis.
    """
    b = lm.get(base)
    m = lm.get(mcp)
    t = lm.get(tip)
    vp = _vec(b, m)
    vf = _vec(m, t)
    np_ = _norm(vp)
    nf = _norm(vf)
    if np_ < 1e-6 or nf < 1e-6:
        return 0.5
    cos_a = _dot(vp, vf) / (np_ * nf)
    return (cos_a + 1.0) / 2.0   # map [−1, 1] → [0, 1]


def _hand_size(lm: HandLandmarks) -> float:
    """Wrist → middle MCP distance. Used to normalise pinch distances."""
    return max(_dist(lm.get(WRIST), lm.get(MIDDLE_MCP)), 0.01)


def _pinch_norm(lm: HandLandmarks, tip_a: int, tip_b: int) -> float:
    """Distance between two fingertips, normalised by hand size."""
    return _dist(lm.get(tip_a), lm.get(tip_b)) / _hand_size(lm)


# ─────────────────────────────────────────────────────────────────────────────
# Gesture enum + result
# ─────────────────────────────────────────────────────────────────────────────

class Gesture(Enum):
    NONE = auto()
    POINTING = auto()
    PINCH = auto()
    RIGHT_CLICK = auto()
    OPEN_PALM = auto()
    FIST = auto()
    VICTORY = auto()
    THUMBS_UP = auto()
    ROCK_ON = auto()
    THREE_FINGERS = auto()
    SWIPE_LEFT = auto()
    SWIPE_RIGHT = auto()
    SWIPE_UP = auto()
    VOLUME_CONTROL = auto()
    SCREENSHOT = auto()


@dataclass
class GestureResult:
    gesture: Gesture = Gesture.NONE
    cursor_position: Optional[tuple[float, float]] = None
    confidence: float = 0.0
    hand_count: int = 0
    volume_level: Optional[float] = None
    scroll_delta: float = 0.0
    active_hand: str = "none"


# ─────────────────────────────────────────────────────────────────────────────
# Recognizer
# ─────────────────────────────────────────────────────────────────────────────

class GestureRecognizer:
    """
    Vector-based gesture recogniser.

    Each finger gets an extension SCORE (0–1) computed from the angle between
    the palm direction and the finger direction. This is orientation-independent:
    it produces the same result whether the hand is upright, tilted, or rotated.

    Normalised pinch distances (divided by hand size) make thresholds
    independent of how far the hand is from the camera.

    Hysteresis:
      - A new gesture must appear for `confirm_frames` consecutive frames.
      - A confirmed gesture holds for `release_frames` of disagreement before releasing.
    """

    def __init__(self, cfg: GestureConfig):
        self._cfg = cfg
        self._history: deque[Gesture] = deque(maxlen=cfg.confirm_frames)
        self._confirmed: Gesture = Gesture.NONE
        self._release_ctr: int = 0

        self._wrist_hist: deque[tuple[float, float, float]] = deque(maxlen=24)
        self._swipe_hold: float = 0.0
        self._prev_index_y: Optional[float] = None

    # ── Public ──────────────────────────────────────────────────────────── #

    def update(
        self,
        lm: Optional[HandLandmarks],
        lm2: Optional[HandLandmarks] = None,
    ) -> GestureResult:
        now = time.monotonic()
        hand_count = sum(1 for h in (lm, lm2) if h is not None)

        if lm is None:
            self._reset()
            return GestureResult(hand_count=0)

        if lm2 is not None:
            two = self._two_hand(lm, lm2)
            if two is not None:
                self._confirmed = two
                return self._result(two, lm, hand_count, now)

        raw = self._one_hand(lm, now)
        self._confirmed = self._hysteresis(raw)
        return self._result(self._confirmed, lm, hand_count, now)

    # ── Reset ────────────────────────────────────────────────────────────── #

    def _reset(self) -> None:
        self._history.clear()
        self._confirmed = Gesture.NONE
        self._release_ctr = 0
        self._wrist_hist.clear()
        self._prev_index_y = None

    # ── Hysteresis ───────────────────────────────────────────────────────── #

    def _hysteresis(self, raw: Gesture) -> Gesture:
        self._history.append(raw)

        if raw == self._confirmed:
            self._release_ctr = 0
            return self._confirmed

        self._release_ctr += 1

        # New gesture confirmed if last N frames all agree
        n = self._cfg.confirm_frames
        recent = list(self._history)[-n:]
        if len(recent) >= n and len(set(recent)) == 1:
            self._release_ctr = 0
            return raw

        # Release confirmed gesture after enough disagreement
        if self._release_ctr >= self._cfg.release_frames:
            self._release_ctr = 0
            return Gesture.NONE

        return self._confirmed

    # ── Two-hand ─────────────────────────────────────────────────────────── #

    def _two_hand(self, a: HandLandmarks, b: HandLandmarks) -> Optional[Gesture]:
        pa, pb = self._palm(a), self._palm(b)
        if pa and pb:
            return Gesture.SCREENSHOT
        if pa or pb:
            other = b if pa else a
            if _pinch_norm(other, THUMB_TIP, INDEX_TIP) < self._cfg.pinch_norm * 1.8:
                self._last_vol_spread = _dist(a.get(WRIST), b.get(WRIST))
                return Gesture.VOLUME_CONTROL
        return None

    # ── One-hand ─────────────────────────────────────────────────────────── #

    def _one_hand(self, lm: HandLandmarks, now: float) -> Gesture:
        wx, wy = lm.get(WRIST)
        self._wrist_hist.append((wx, wy, now))

        # Compute extension scores for all four fingers once
        si = _ext_score(lm, WRIST, INDEX_MCP,  INDEX_TIP)
        sm = _ext_score(lm, WRIST, MIDDLE_MCP, MIDDLE_TIP)
        sr = _ext_score(lm, WRIST, RING_MCP,   RING_TIP)
        sp = _ext_score(lm, WRIST, PINKY_MCP,  PINKY_TIP)
        st = _ext_score(lm, THUMB_CMC, THUMB_MCP, THUMB_TIP)

        ext = self._cfg.ext_threshold
        curl = self._cfg.curl_threshold

        def E(s): return s > ext
        def C(s): return s < curl

        hs = _hand_size(lm)
        ti_norm  = _pinch_norm(lm, THUMB_TIP, INDEX_TIP)
        tm_norm  = _pinch_norm(lm, THUMB_TIP, MIDDLE_TIP)
        im_norm  = _dist(lm.get(INDEX_TIP), lm.get(MIDDLE_TIP)) / hs

        # ── Priority order ───────────────────────────────────────────── #

        # 1. Open palm (safety — highest priority)
        if self._palm_scores(si, sm, sr, sp, ext):
            return Gesture.OPEN_PALM

        # 2. Three fingers (index+middle+ring up, pinky curled)
        if E(si) and E(sm) and E(sr) and C(sp) and ti_norm > self._cfg.no_pinch_norm:
            return Gesture.THREE_FINGERS

        # 3. Victory / scroll (index+middle up, ring+pinky curled, visible spread)
        if E(si) and E(sm) and C(sr) and C(sp) and ti_norm > self._cfg.no_pinch_norm and im_norm > self._cfg.victory_spread_norm:
            return Gesture.VICTORY

        # 4. Rock on (index+pinky up, middle+ring curled)
        if E(si) and C(sm) and C(sr) and E(sp):
            return Gesture.ROCK_ON

        # 5. Right-click: thumb touches MIDDLE, index extended.
        #    Middle must score > ext_threshold so it's "reaching up" — NOT the
        #    naturally hanging position seen during pointing (where sm is low).
        if tm_norm < self._cfg.right_pinch_norm and E(si) and sm > ext and C(sr) and C(sp) and ti_norm > self._cfg.pinch_norm * 1.4:
            return Gesture.RIGHT_CLICK

        # 6. Pinch (left click): thumb touches INDEX, other fingers curled.
        if ti_norm < self._cfg.pinch_norm and C(sm) and C(sr):
            return Gesture.PINCH

        # 7. Pointing: index extended, middle CLEARLY curled (score < curl).
        #    The curl threshold is different from the middle-score check in right-click,
        #    creating a dead zone (curl < sm < ext) that absorbs ambiguous positions.
        if E(si) and C(sm) and C(sr) and C(sp) and ti_norm > self._cfg.no_pinch_norm:
            return Gesture.POINTING

        # 8. Thumbs up: all 4 fingers curled, thumb extended upward
        if C(si) and C(sm) and C(sr) and C(sp) and E(st):
            return Gesture.THUMBS_UP

        # 9. Fist: all 4 fingers curled, thumb not extended
        if C(si) and C(sm) and C(sr) and C(sp) and not E(st):
            return Gesture.FIST

        # 10. Swipe (velocity on neutral hand)
        swipe = self._swipe(now)
        if swipe:
            return swipe

        return Gesture.NONE

    # ── Helpers ──────────────────────────────────────────────────────────── #

    def _palm(self, lm: HandLandmarks) -> bool:
        si = _ext_score(lm, WRIST, INDEX_MCP,  INDEX_TIP)
        sm = _ext_score(lm, WRIST, MIDDLE_MCP, MIDDLE_TIP)
        sr = _ext_score(lm, WRIST, RING_MCP,   RING_TIP)
        sp = _ext_score(lm, WRIST, PINKY_MCP,  PINKY_TIP)
        t = self._cfg.palm_open_threshold
        return all(s > t for s in (si, sm, sr, sp))

    def _palm_scores(self, si, sm, sr, sp, t) -> bool:
        return si > t and sm > t and sr > t and sp > t

    def _swipe(self, now: float) -> Optional[Gesture]:
        cfg = self._cfg.swipe
        if now < self._swipe_hold:
            return None
        h = list(self._wrist_hist)
        if len(h) < cfg.min_frames:
            return None
        w = h[-cfg.max_frames:]
        dt = w[-1][2] - w[0][2]
        if dt <= 0:
            return None
        vx = (w[-1][0] - w[0][0]) / dt
        vy = (w[-1][1] - w[0][1]) / dt
        thr = cfg.velocity_threshold
        if abs(vx) > thr and abs(vx) > abs(vy) * 1.8:
            self._swipe_hold = now + cfg.cooldown_ms / 1000.0
            self._wrist_hist.clear()
            return Gesture.SWIPE_LEFT if vx < 0 else Gesture.SWIPE_RIGHT
        if vy < -thr and abs(vy) > abs(vx) * 1.8:
            self._swipe_hold = now + cfg.cooldown_ms / 1000.0
            self._wrist_hist.clear()
            return Gesture.SWIPE_UP
        return None

    # ── Result builder ────────────────────────────────────────────────────── #

    def _result(self, gesture: Gesture, lm: HandLandmarks, hand_count: int, now: float) -> GestureResult:
        cursor: Optional[tuple] = None
        scroll_delta = 0.0
        vol: Optional[float] = None

        if gesture in (Gesture.POINTING, Gesture.PINCH, Gesture.RIGHT_CLICK, Gesture.VICTORY, Gesture.FIST):
            cursor = lm.get(INDEX_TIP)

        if gesture == Gesture.VOLUME_CONTROL:
            spread = getattr(self, "_last_vol_spread", 0.15)
            from config.settings import CONFIG
            vmin, vmax = CONFIG.volume.spread_min, CONFIG.volume.spread_max
            vol = max(0.0, min(1.0, (spread - vmin) / max(vmax - vmin, 1e-6)))

        if gesture == Gesture.VICTORY:
            iy = lm.get(INDEX_TIP)[1]
            if self._prev_index_y is not None:
                scroll_delta = (self._prev_index_y - iy) * 65.0
            self._prev_index_y = iy
        else:
            self._prev_index_y = None

        return GestureResult(
            gesture=gesture,
            cursor_position=cursor,
            confidence=1.0,
            hand_count=hand_count,
            volume_level=vol,
            scroll_delta=scroll_delta,
            active_hand="both" if hand_count > 1 else "right",
        )
