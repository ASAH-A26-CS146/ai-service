"""Konfigurasi logging terstruktur BloomCraft AI (stdout/stderr untuk Docker & systemd)."""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import settings


BASE_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "bloomcraft.log"


def setup_logging() -> None:
    """Mengatur logging terstruktur ke stdout (dan file opsional jika LOG_TO_FILE=true)."""
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    log_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%dT%H:%M:%S%z")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Hindari handler ganda ketika konfigurasi dipanggil kembali.
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)

    if settings.LOG_TO_FILE:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging aktif (level=%s, log_to_file=%s)",
        settings.LOG_LEVEL.upper(),
        settings.LOG_TO_FILE,
    )
