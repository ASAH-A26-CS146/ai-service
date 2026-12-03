import os
from pathlib import Path
from dotenv import load_dotenv

# Menentukan direktori utama project
BASE_DIR = Path(__file__).resolve().parents[2]

# Memuat konfigurasi dari file .env
load_dotenv(BASE_DIR / ".env")


class Settings:
    # Direktori utama project
    BASE_DIR = BASE_DIR

    # Konfigurasi Gemini
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL_NAME = os.getenv(
        "GEMINI_MODEL_NAME",
        "gemini-3.5-flash-lite"
    )
    GEMINI_TEMPERATURE = float(
        os.getenv("GEMINI_TEMPERATURE", "0.1")
    )

    # Konfigurasi WhatsApp
    WHATSAPP_BUSINESS_NUMBER = os.getenv(
        "WHATSAPP_BUSINESS_NUMBER", ""
    )

    # Konfigurasi FastAPI
    APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
    APP_PORT = int(os.getenv("APP_PORT", "8000"))

    # Konfigurasi rekomendasi
    MAX_RECOMMENDED_PRODUCTS = int(
        os.getenv("MAX_RECOMMENDED_PRODUCTS", "3")
    )

    # Path AE-1
    AE1_DIR = BASE_DIR / "ai-ae-1"
    NBQ_MODEL_PATH = AE1_DIR / "models" / "nbq_tfidf_lr.joblib"
    LLM_PROMPT_PATH = AE1_DIR / "prompts" / "prompt_final.txt"

    # Path dataset produk
    PRODUCTS_PATH = BASE_DIR / "data" / "dummy_dataset_buket.csv"


settings = Settings()
