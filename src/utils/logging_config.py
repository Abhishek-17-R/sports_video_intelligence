"""Structured logging configuration."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from config.settings import get_settings

_CONFIGURED = False


def setup_logging(level: Optional[str] = None, log_file: Optional[Path] = None) -> logging.Logger:
    """Configure root logger for console and optional file logging."""
    global _CONFIGURED
    settings = get_settings()
    resolved_level = getattr(logging, (level or settings.log_level).upper(), logging.INFO)

    root_logger = logging.getLogger("sports_video_intelligence")
    root_logger.setLevel(resolved_level)

    if not _CONFIGURED:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        target_log = log_file or (settings.outputs_dir / "sports_intelligence.log")
        try:
            target_log.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(target_log, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError:
            pass

        _CONFIGURED = True

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the application namespace."""
    setup_logging()
    return logging.getLogger(f"sports_video_intelligence.{name}")
