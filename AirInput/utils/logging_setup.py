# utils/logging_setup.py
# Configures application-wide logging.
# Call setup_logging() once at startup before any modules are imported.

import logging
import sys
from pathlib import Path


def setup_logging(log_dir: str = "logs", level: int = logging.INFO) -> None:
    """
    Configure root logger with:
    - Console handler (INFO and above)
    - File handler (DEBUG and above, writes to logs/airinput.log)
    """
    Path(log_dir).mkdir(exist_ok=True)
    log_file = Path(log_dir) / "airinput.log"

    fmt = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    datefmt = "%H:%M:%S"

    logging.basicConfig(
        level=logging.DEBUG,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        ],
    )

    # Suppress noisy third-party loggers
    logging.getLogger("mediapipe").setLevel(logging.WARNING)
    logging.getLogger("absl").setLevel(logging.WARNING)
