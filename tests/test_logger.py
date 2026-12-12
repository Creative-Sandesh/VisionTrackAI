import logging
from logging.handlers import RotatingFileHandler

import pytest

from src.logger import setup_logger


def test_logger_rotation_and_reconfiguration(tmp_path):
    name = "visiontrack-test-logger"
    logger = setup_logger(name=name, log_dir=tmp_path / "first", level="DEBUG")
    try:
        assert logger.level == logging.DEBUG
        assert len(logger.handlers) == 2
        assert setup_logger(name=name, log_dir=tmp_path / "first") is logger
        assert len(logger.handlers) == 2
        file_handler = next(
            h for h in logger.handlers if isinstance(h, RotatingFileHandler)
        )
        assert file_handler.maxBytes == 5 * 1024 * 1024
        assert file_handler.backupCount == 3
        logger.info("first message")
        assert "first message" in (tmp_path / "first" / "visiontrack.log").read_text()
        setup_logger(name=name, log_dir=tmp_path / "second", level="ERROR")
        assert len(logger.handlers) == 2
        assert logger.level == logging.ERROR
        logger.error("second message")
        assert "second message" in (tmp_path / "second" / "visiontrack.log").read_text()
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()


def test_invalid_log_level(tmp_path):
    with pytest.raises(ValueError, match="Invalid log level"):
        setup_logger(name="visiontrack-invalid", log_dir=tmp_path, level="TRACE")
