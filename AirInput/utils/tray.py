from __future__ import annotations

import threading
import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_ICON_SIZE = 64


def _make_icon_image(enabled: bool):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (_ICON_SIZE, _ICON_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = (0, 20, 10, 220) if enabled else (20, 0, 0, 200)
    draw.ellipse([2, 2, 61, 61], fill=bg)
    color = (0, 255, 140) if enabled else (255, 50, 50)
    draw.ellipse([12, 12, 51, 51], outline=color, width=4)
    dot = (0, 200, 100) if enabled else (200, 40, 40)
    draw.ellipse([26, 26, 37, 37], fill=dot)
    return img


class TrayIcon:
    def __init__(
        self,
        on_toggle: Callable,
        on_open_dashboard: Callable,
        on_quit: Callable,
    ):
        self._on_toggle = on_toggle
        self._on_open = on_open_dashboard
        self._on_quit = on_quit
        self._icon = None
        self._thread: Optional[threading.Thread] = None
        self._enabled = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import pystray
            from pystray import MenuItem, Menu

            def _toggle(icon, item):
                self._on_toggle()
                self._enabled = not self._enabled
                icon.icon = _make_icon_image(self._enabled)

            def _open(icon, item):
                self._on_open()

            def _quit(icon, item):
                icon.stop()
                self._on_quit()

            menu = Menu(
                MenuItem("Enable / Disable", _toggle, default=False),
                MenuItem("Open Dashboard", _open),
                Menu.SEPARATOR,
                MenuItem("Quit AirInput", _quit),
            )

            self._icon = pystray.Icon(
                "AirInput",
                icon=_make_icon_image(False),
                title="AirInput — Hand Gesture Control",
                menu=menu,
            )
            self._icon.run()
        except Exception as e:
            logger.warning("System tray unavailable: %s", e)

    def update_state(self, enabled: bool) -> None:
        if self._icon and self._enabled != enabled:
            self._enabled = enabled
            try:
                self._icon.icon = _make_icon_image(enabled)
            except Exception:
                pass

    def stop(self) -> None:
        if self._icon:
            try:
                self._icon.stop()
            except Exception:
                pass
