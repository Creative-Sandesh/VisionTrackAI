
import logging

from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logger(
    name="visiontrack",
    log_dir="logs",
    level="INFO"
):

    # Create log directory
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Initialize application logger
    logger = logging.getLogger(name)

    log_level = getattr(
        logging,
        level.upper(),
        None
    )

    if not isinstance(log_level, int):
        raise ValueError(f"Invalid log level: {level}")

    logger.setLevel(log_level)
    logger.propagate = False

    # Prevent duplicate handlers
    if logger.handlers:
        return logger

    # Define log format
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    # Configure console output
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Configure rotating log file
    file_handler = RotatingFileHandler(
        log_dir / "visiontrack.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    # Register handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
