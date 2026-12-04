
"""Konfigurasi logging BloomCraft AI."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import settings


BASE_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "bloomcraft.log"


def setup_logging():
    """Mengatur logging ke terminal dan file dengan rotasi otomatis."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    log_format = (
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )

    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Hindari handler ganda ketika konfigurasi dipanggil kembali.
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging aktif. File log: %s", LOG_FILE
    )
