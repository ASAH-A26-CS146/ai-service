"""Pusat pembacaan dan validasi konfigurasi aplikasi dari environment variable / .env."""

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_relative: str) -> Path:
    """Resolve relative paths against BASE_DIR while preserving absolute paths."""
    raw = os.getenv(env_key, default_relative).strip() or default_relative
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


def _parse_csv(raw_value: str) -> List[str]:
    """Memecah string dipisahkan koma menjadi daftar bersih tanpa item kosong."""
    return [item.strip() for item in raw_value.split(",") if item.strip()]


class Settings:
    """Konfigurasi terpusat untuk layanan inferensi FastAPI BloomCraft AI."""

    BASE_DIR: Path = BASE_DIR

    # Kredensial & LLM Gemini
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
    GEMINI_TIMEOUT_MS: int = int(os.getenv("GEMINI_TIMEOUT_MS", "10000"))

    # Pembatasan percakapan publik tanpa login (rate limit & turn limit)
    MAX_MESSAGE_LENGTH: int = int(os.getenv("MAX_MESSAGE_LENGTH", "300"))
    MAX_CHAT_TURNS_PER_SESSION: int = int(os.getenv("MAX_CHAT_TURNS_PER_SESSION", "10"))
    SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
    CHAT_RATE_LIMIT_PER_MINUTE: int = int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "15"))
    CHAT_RATE_LIMIT_PER_HOUR: int = int(os.getenv("CHAT_RATE_LIMIT_PER_HOUR", "60"))
    SELECTION_RATE_LIMIT_PER_MINUTE: int = int(
        os.getenv("SELECTION_RATE_LIMIT_PER_MINUTE", "40")
    )

    # Integrasi Pengaturan Toko (Nomor WhatsApp dinamis) & Fallback
    STORE_SETTINGS_URL: str = os.getenv(
        "STORE_SETTINGS_URL",
        "https://apibloom.perdfolio.space/api/v1/settings",
    ).strip()
    STORE_SETTINGS_TIMEOUT_SECONDS: float = float(
        os.getenv("STORE_SETTINGS_TIMEOUT_SECONDS", "3.0")
    )
    STORE_SETTINGS_CACHE_TTL_SECONDS: int = int(
        os.getenv("STORE_SETTINGS_CACHE_TTL_SECONDS", "300")
    )

    # Integrasi Katalog Produk Dinamis (Single Source of Truth dari Backend Express)
    CATALOG_API_URL: str = os.getenv(
        "CATALOG_API_URL",
        "https://apibloom.perdfolio.space/api/v1/catalog",
    ).strip()
    CATALOG_API_TIMEOUT_SECONDS: float = float(
        os.getenv("CATALOG_API_TIMEOUT_SECONDS", "3.0")
    )
    CATALOG_CACHE_TTL_SECONDS: int = int(
        os.getenv("CATALOG_CACHE_TTL_SECONDS", "300")
    )

    # WhatsApp CTA (fallback opsional & greeting default)
    WHATSAPP_FALLBACK_NUMBER: str = os.getenv("WHATSAPP_FALLBACK_NUMBER", "").strip()
    WHATSAPP_DEFAULT_GREETING: str = os.getenv(
        "WHATSAPP_DEFAULT_GREETING",
        "Halo Kembang Berseri, saya tertarik memesan buket bunga.",
    ).strip()

    # Konfigurasi FastAPI & Keamanan CORS
    APP_ENV: str = os.getenv("APP_ENV", "development").strip()
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0").strip()
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    LOG_TO_FILE: bool = os.getenv("LOG_TO_FILE", "false").strip().lower() == "true"
    CORS_ORIGINS: str = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).strip()

    # Path artefak produksi & katalog produk
    NBQ_MODEL_PATH: Path = _resolve_path(
        "NBQ_MODEL_PATH", "app/ml/models/nbq_tfidf_lr.joblib"
    )
    LLM_PROMPT_PATH: Path = _resolve_path(
        "LLM_PROMPT_PATH", "app/ml/prompts/prompt_final.txt"
    )
    DUMMY_PRODUCTS_PATH: Path = _resolve_path(
        "DUMMY_PRODUCTS_PATH", "data/dummy_products.json"
    )

    # Pengaturan rekomendasi & 2D Bouquet Builder
    MAX_RECOMMENDED_PRODUCTS: int = int(os.getenv("MAX_RECOMMENDED_PRODUCTS", "3"))
    CANVAS_BUILDER_ROUTE: str = (
        os.getenv("CANVAS_BUILDER_ROUTE", "/builder").strip() or "/builder"
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return _parse_csv(self.CORS_ORIGINS)


settings = Settings()
