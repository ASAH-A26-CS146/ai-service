"""Pusat pembacaan dan validasi konfigurasi aplikasi dari file .env."""

import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_relative: str) -> Path:
    """Resolve relative paths against BASE_DIR while preserving absolute paths."""
    raw = os.getenv(env_key, default_relative).strip() or default_relative
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


class Settings:
    """Konfigurasi terpusat untuk layanan inferensi FastAPI BloomCraft AI."""

    BASE_DIR: Path = BASE_DIR

    # Kredensial & LLM Gemini
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite").strip()
    GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))

    # WhatsApp CTA
    WHATSAPP_BUSINESS_NUMBER: str = os.getenv("WHATSAPP_BUSINESS_NUMBER", "").strip()
    WHATSAPP_DEFAULT_GREETING: str = os.getenv(
        "WHATSAPP_DEFAULT_GREETING",
        "Halo Kembang Berseri, saya tertarik memesan buket bunga.",
    ).strip()

    # Konfigurasi FastAPI
    APP_ENV: str = os.getenv("APP_ENV", "development").strip()
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0").strip()
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    MAX_MESSAGES_PER_SESSION: int = int(
        os.getenv("MAX_MESSAGES_PER_SESSION", "20")
    )

    # Path artefak produksi & dummy dataset
    NBQ_MODEL_PATH: Path = _resolve_path("NBQ_MODEL_PATH", "ai-ae-1/models/nbq_tfidf_lr.joblib")
    LLM_PROMPT_PATH: Path = _resolve_path("LLM_PROMPT_PATH", "ai-ae-1/prompts/prompt_final.txt")
    DUMMY_PRODUCTS_PATH: Path = _resolve_path("DUMMY_PRODUCTS_PATH","ai-ae-1/data/dummy_dataset_buket.csv")

    # Pengaturan rekomendasi & 2D Canvas Builder
    MAX_RECOMMENDED_PRODUCTS: int = int(os.getenv("MAX_RECOMMENDED_PRODUCTS", "3"))
    CANVAS_BUILDER_ROUTE: str = os.getenv("CANVAS_BUILDER_ROUTE", "/builder").strip() or "/builder"


settings = Settings()
