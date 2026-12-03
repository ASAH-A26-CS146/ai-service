
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ai_ae_2.api.v1.chat import router as chat_router
from ai_ae_2.services.catalog_service import load_products


# ==========================================
# 1. KONFIGURASI LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# 2. LIFESPAN APLIKASI
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Memulai aplikasi BloomCraft AI AE-2")

    try:
        # Memuat dataset saat aplikasi dimulai
        df_produk = load_products()

        app.state.dataset_loaded = True

        logger.info(
            "Dataset berhasil dimuat: %s produk",
            len(df_produk)
        )

    except Exception:
        app.state.dataset_loaded = False

        logger.exception(
            "Gagal memuat dataset produk"
        )

        raise

    yield

    logger.info("Aplikasi BloomCraft AI AE-2 dihentikan")


# ==========================================
# 3. MEMBUAT APLIKASI FASTAPI
# ==========================================

app = FastAPI(
    title="BloomCraft AI - AE-2",
    description=(
        "API chatbot rekomendasi buket bunga "
        "dengan integrasi NBQ dan Gemini LLM"
    ),
    version="2.0.0",
    lifespan=lifespan
)


# ==========================================
# 4. MENGHUBUNGKAN ROUTER
# ==========================================

app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["Chat"]
)


# ==========================================
# 5. ENDPOINT HOME
# ==========================================

@app.get("/")
def home():

    return {
        "success": True,
        "message": "BloomCraft AI AE-2 is running"
    }


# ==========================================
# 6. ENDPOINT HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    dataset_status = getattr(
        app.state,
        "dataset_loaded",
        False
    )

    return {
        "success": True,
        "service": "BloomCraft AI AE-2",
        "status": "healthy" if dataset_status else "unhealthy",
        "components": {
            "nbq": "loaded",
            "gemini": "configured",
            "dataset": "loaded" if dataset_status else "not_loaded"
        }
    }


# ==========================================
# 7. ENDPOINT DATASET
# ==========================================

@app.get("/dataset")
def lihat_dataset():

    df_produk = load_products()

    return {
        "success": True,
        "total_produk": len(df_produk),
        "produk": df_produk.to_dict(orient="records")
    }
