"""Rotated errors.log. Entries carry lengths and verdicts, never text bodies (gateway rule)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from tts_hub.config import home

LOGGER_NAME = "tts_hub"
_MAX_BYTES = 1_000_000
_BACKUPS = 3

_logger: logging.Logger | None = None


def get_logger() -> logging.Logger:
    global _logger
    if _logger is not None:
        return _logger
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    log_path = Path(home()) / "errors.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_path, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    _logger = logger
    return logger
