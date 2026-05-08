import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import threading
import logging
import time

import cv2

from utils.logging_setup import setup_logging
from config.settings import CONFIG, save_config
from core.camera import Camera
from core.hand_tracker import HandTracker
from core.calibration import CalibrationSession, load_calibration
from gestures.recognizer import GestureRecognizer, Gesture
from control.mouse_controller import MouseController
from utils.overlay import OverlayRenderer
from utils.smoother import LandmarkSmoother
from utils.tray import TrayIcon
from gui.dashboard import DashboardState, run_dashboard

setup_logging()
logger = logging.getLogger(__name__)

_QUIT_FLAG = threading.Event()


def _launch_gui(state: DashboardState) -> threading.Thread:
    t = threading.Thread(target=run_dashboard, args=(state,), daemon=True)
    t.start()
    return t


def run() -> None:
    logger.info("=" * 50)
    logger.info("AirInput starting")
    logger.info("=" * 50)

    # Load calibration into gesture config
    load_calibration(CONFIG.calibration)
    if CONFIG.calibration.calibrated:
        CONFIG.gesture.pinch_threshold = CONFIG.calibration.pinch_threshold
        CONFIG.gesture.palm_open_threshold = CONFIG.calibration.palm_open_threshold

    state = DashboardState()
    camera = Camera(CONFIG.camera)
    tracker = HandTracker(CONFIG.tracking)
    recognizer = GestureRecognizer(CONFIG.gesture)
    mouse = MouseController(CONFIG.mouse, CONFIG.kalman, CONFIG.scroll)
    overlay = OverlayRenderer(CONFIG.overlay)
    smoother1 = LandmarkSmoother(alpha=0.55)
    smoother2 = LandmarkSmoother(alpha=0.55)

    mouse.control_enabled = CONFIG.start_with_control_enabled

    calibration: CalibrationSession | None = None
    calibration_requested = False

    def _start_calibration():
        nonlocal calibration, calibration_requested
        calibration_requested = True

    def _on_calibration_done(cal_cfg):
        CONFIG.gesture.pinch_threshold = cal_cfg.pinch_threshold
        save_config(CONFIG)
        logger.info("Calibration applied.")

    # System tray
    tray = TrayIcon(
        on_toggle=mouse.toggle_control,
        on_open_dashboard=lambda: None,  # GUI already open
        on_quit=_QUIT_FLAG.set,
    )
    tray.start()

    # GUI callbacks
    state.on_toggle_control = mouse.toggle_control
    state.on_reset_smoothing = mouse.reset_smoothing
    state.on_quit = _QUIT_FLAG.set

    gui_thread = _launch_gui(state)

    frame_times: list[float] = []

    try:
        camera.open()
        tracker.start()
        logger.info("Ready — SPACE=toggle  Q=quit  R=reset  C=calibrate")

        while not _QUIT_FLAG.is_set():
            t0 = time.monotonic()

            # 1. Capture
            frame = camera.read_frame()
            if frame is None:
                logger.error("Frame capture failed — exiting.")
                break

            # 2. Track + smooth landmarks
            lm1_raw, lm2_raw = tracker.process(frame)
            lm1 = smoother1.smooth(lm1_raw)
            lm2 = smoother2.smooth(lm2_raw)

            # 3. Calibration (runs over normal loop when active)
            if calibration_requested:
                calibration = CalibrationSession(CONFIG.calibration, _on_calibration_done)
                calibration.start()
                calibration_requested = False

            if calibration is not None and calibration.is_running:
                done = calibration.update(frame, lm1)
                if done:
                    calibration = None
                cv2.imshow(CONFIG.overlay.window_title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            # 4. Recognise
            result = recognizer.update(lm1, lm2)

            # 5. Control
            mouse.process(result)

            # 6. Draw landmarks
            if CONFIG.overlay.show_landmarks:
                if lm1 is not None:
                    tracker.draw_landmarks(
                        frame, lm1,
                        CONFIG.overlay.color_skeleton,
                        CONFIG.overlay.glow_enabled,
                    )
                if lm2 is not None:
                    tracker.draw_landmarks(
                        frame, lm2,
                        CONFIG.overlay.color_active,
                        CONFIG.overlay.glow_enabled,
                    )

            # 7. Overlay render
            overlay.render(
                frame, result, mouse.control_enabled,
                volume_level=mouse.volume_level,
            )

            # 8. GUI preview feed
            if not state.frame_queue.full():
                state.frame_queue.put_nowait(frame.copy())

            # 9. Shared state
            frame_times.append(time.monotonic() - t0)
            if len(frame_times) > 30:
                fps = 30.0 / sum(frame_times[-30:])
                frame_times = frame_times[-30:]
            else:
                fps = len(frame_times) / max(sum(frame_times), 1e-6)

            state.update(
                gesture=result.gesture,
                fps=fps,
                control_enabled=mouse.control_enabled,
                hand_count=result.hand_count,
                volume=mouse.volume_level,
                volume_available=mouse.volume_available,
                is_dragging=mouse.is_dragging,
                stats=dict(mouse.stats),
            )

            # 10. Tray icon sync
            tray.update_state(mouse.control_enabled)

            # 11. Display
            cv2.imshow(CONFIG.overlay.window_title, frame)

            # 12. Keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit.")
                break
            elif key == ord(" "):
                mouse.toggle_control()
            elif key == ord("r"):
                mouse.reset_smoothing()
            elif key == ord("c"):
                _start_calibration()

    except RuntimeError as e:
        logger.error("Fatal: %s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        _QUIT_FLAG.set()
        tray.stop()
        tracker.stop()
        camera.release()
        cv2.destroyAllWindows()
        save_config(CONFIG)
        logger.info("AirInput shut down cleanly.")


if __name__ == "__main__":
    run()
