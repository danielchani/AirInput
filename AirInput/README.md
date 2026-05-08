<div align="center">

# ✋ AirInput

### Control your entire desktop with hand gestures — no hardware required.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-0F9D58?style=flat-square)](https://mediapipe.dev/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?style=flat-square&logo=windows&logoColor=white)](https://www.microsoft.com/windows)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

AirInput uses your webcam and real-time AI hand tracking to turn hand gestures into mouse movements, clicks, scrolls, and system actions — with zero additional hardware.

</div>

---

## Features

- **15 hand gestures** mapped to common desktop actions
- **Kalman-filter cursor smoothing** with velocity prediction for natural movement
- **Pinch-to-drag** — hold a pinch to drag, tap to click, double-tap to double-click
- **Scroll with inertia** — flick your fingers and momentum carries the scroll
- **System volume control** — spread hands to adjust volume in real time
- **Swipe gestures** — browser back/forward, show desktop
- **Screenshot capture** — raise both palms simultaneously
- **Live GUI dashboard** — gesture status, camera preview, FPS, session stats, settings sliders
- **System tray integration** — runs quietly in the background
- **Per-user calibration** — auto-measures your pinch threshold for any hand size
- **Neon overlay** — real-time hand skeleton with glow, cursor trail, click pulse animation
- **Config persistence** — all settings saved to `config.json` automatically

---

## Gesture Reference

| Gesture | Hand Shape | Action |
|---|---|---|
| ☝ **Pointing** | Index finger extended, others curled | Move cursor |
| 🤏 **Pinch** | Thumb touches index tip | Left click · hold to drag · double-tap to double-click |
| ✌ **Right Click** | Index extended, thumb touches middle tip | Right click |
| ✋ **Open Palm** | All fingers spread wide | **Disable control** (safety) |
| ✊ **Fist** | All fingers curled | Drag mode (mouseDown until released) |
| ✌ **Victory / V** | Index + middle extended with spread | Scroll up / down |
| 👍 **Thumbs Up** | Thumb up, all others curled | Confirm / Enter |
| 🤘 **Rock On** | Index + pinky extended | Media play / pause |
| 3️⃣ **Three Fingers** | Index + middle + ring extended | Task View (Win + Tab) |
| ← **Swipe Left** | Quick horizontal wrist movement left | Browser back (Alt + ←) |
| → **Swipe Right** | Quick horizontal wrist movement right | Browser forward (Alt + →) |
| ↑ **Swipe Up** | Quick upward wrist movement | Show desktop (Win + D) |
| 🔊 **Volume** | One palm open + other hand pinch spread | Adjust system volume |
| 📷 **Screenshot** | Both palms open simultaneously | Save screenshot to `/screenshots` |

---

## Requirements

- **Python** 3.10 or newer
- **Webcam** (any USB or built-in camera)
- **Windows 10 / 11** (primary target; Linux/macOS require minor changes to volume and tray)
- At least **4 GB RAM** and any modern dual-core CPU

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/AirInput.git
cd AirInput
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The MediaPipe hand landmark model (`hand_landmarker.task`, ~8 MB) is downloaded automatically on first run. No manual setup required.

---

## Running

```bash
python main.py
```

A camera preview window opens alongside the GUI dashboard.  
Control is **disabled by default** — click **ENABLE** in the dashboard or press `Space`.

### Keyboard shortcuts (camera window focused)

| Key | Action |
|---|---|
| `Space` | Toggle gesture control on / off |
| `C` | Start hand calibration wizard |
| `R` | Reset cursor smoothing to current position |
| `Q` | Quit |

---

## How It Works

```
Webcam Frame
    └─► HandTracker        (MediaPipe — detects 21 3D landmarks per hand)
            └─► LandmarkSmoother   (EMA filter — removes per-frame jitter)
                    └─► GestureRecognizer   (vector-based scoring — orientation-independent)
                            └─► MouseController    (Kalman filter + PyAutoGUI)
                                    └─► OverlayRenderer + Dashboard GUI
```

### Gesture recognition engine

Each finger receives an **extension score** (0 – 1) computed from the dot product of the palm-direction vector (wrist → MCP) and the finger-direction vector (MCP → tip). This approach is orientation-independent — it works correctly even when the hand is tilted or rotated, unlike simpler Y-coordinate comparisons.

Pinch distances are **normalised by hand size** (wrist-to-middle-MCP distance), making thresholds scale-invariant regardless of how close or far the hand is from the camera.

A dead zone between the "extended" (> 0.62) and "curled" (< 0.38) thresholds absorbs ambiguous positions to prevent false triggers.

Gestures require **4 consecutive matching frames** to confirm and **3 frames of disagreement** to release, providing stable detection without lag.

---

## Project Structure

```
AirInput/
│
├── main.py                     # Composition root — wires all modules, runs the loop
│
├── config/
│   └── settings.py             # All config dataclasses + JSON load/save
│
├── core/
│   ├── camera.py               # OpenCV webcam wrapper
│   ├── hand_tracker.py         # MediaPipe landmark detection (auto-detects API version)
│   └── calibration.py          # Interactive 3-step calibration wizard
│
├── gestures/
│   └── recognizer.py           # Vector-based gesture classification (pure logic, no side effects)
│
├── control/
│   └── mouse_controller.py     # Kalman cursor, clicks, drag, scroll inertia, volume, dwell
│
├── utils/
│   ├── overlay.py              # Futuristic OpenCV overlay (glow, trails, animations)
│   ├── smoother.py             # EMA landmark smoother
│   ├── tray.py                 # System tray icon (pystray)
│   └── logging_setup.py        # File + console logging
│
├── gui/
│   └── dashboard.py            # CustomTkinter live dashboard
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Configuration

Settings are stored in `config.json` (auto-generated on first run, excluded from version control). You can also adjust them live using the **Settings** tab in the dashboard.

| Setting | Default | Description |
|---|---|---|
| `gesture.pinch_norm` | `0.19` | Pinch sensitivity — fraction of hand size |
| `gesture.ext_threshold` | `0.62` | Minimum extension score to count as "extended" |
| `gesture.curl_threshold` | `0.38` | Maximum extension score to count as "curled" |
| `mouse.drag_hold_ms` | `500` | Milliseconds to hold a pinch before drag starts |
| `mouse.double_click_ms` | `380` | Window for a double-click (two pinches) |
| `mouse.dwell_enabled` | `false` | Auto-click when cursor is held still |
| `mouse.dwell_ms` | `1400` | Dwell time in milliseconds |
| `kalman.velocity_weight` | `0.3` | Cursor prediction strength |
| `scroll.speed` | `6.0` | Scroll multiplier |
| `mouse.scroll_inertia` | `0.78` | Scroll momentum decay per frame |

---

## Calibration

Run the in-app calibration to tune gesture thresholds to your specific hand size and distance from the camera:

1. Press **`C`** in the camera window (or click **CALIBRATE** in the dashboard).
2. Follow the 3-step on-screen prompts:
   - Hold an open palm in the center of frame
   - Pinch your thumb and index finger together
   - Relax your hand naturally
3. Calibration saves to `calibration.json` and applies immediately.

---

## Security & Safety

- Gesture control starts **disabled** on every launch.
- The **open palm** gesture immediately disables control at any time.
- `config.json` and `calibration.json` contain no credentials or personal data — only numeric tuning values.
- The MediaPipe model runs **entirely on-device** — no data leaves your machine.
- `pyautogui.FAILSAFE` is disabled by design (the open-palm gesture acts as the failsafe instead).
- All file paths are constructed with `pathlib.Path` to prevent path-injection issues.
- No `eval()`, `exec()`, `subprocess`, or shell commands are used anywhere.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Camera not opening | Check another app isn't using the webcam. Try changing `camera.device_index` in the dashboard Settings tab. |
| Gestures feel laggy | Lower `kalman.velocity_weight` or disable Kalman in Settings and use EMA instead. |
| Pinch triggers too easily | Increase `gesture.pinch_norm` in Settings. |
| Pointing accidentally right-clicks | Run calibration (`C` key) to set accurate thresholds for your hand. |
| Volume control unavailable | `pycaw` requires Windows. Install it with `pip install pycaw`. |
| MediaPipe model not found | Delete `hand_landmarker.task` if corrupt — it will re-download on next launch. |

---

## Contributing

Contributions are welcome. Please open an issue first to discuss significant changes.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push and open a pull request

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with Python · OpenCV · MediaPipe · CustomTkinter · PyAutoGUI
</div>
