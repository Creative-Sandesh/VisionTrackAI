import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(name="visiontrack", log_dir="logs", level="INFO"):

    if not isinstance(level, str) or level.upper() not in (
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ):
        raise ValueError(f"Invalid log level: {level}")

    log_level = getattr(logging, level.upper())
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = (log_dir / "visiontrack.log").resolve()
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.propagate = False

    owned = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_visiontrack_owned", False)
    ]
    if owned and any(
        isinstance(handler, RotatingFileHandler)
        and Path(handler.baseFilename) == log_file
        for handler in owned
    ):
        return logger

    for handler in owned:
        logger.removeHandler(handler)
        handler.close()

    # Define log format
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Configure console output
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Configure rotating log file
    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    # Register handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    console_handler._visiontrack_owned = True
    file_handler._visiontrack_owned = True

    return logger
