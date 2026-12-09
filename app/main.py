"""Entry point FastAPI Inference-Only BloomCraft AI dengan lifespan caching."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.v1.chat import router as chat_router
from app.core.config import settings
from app.ml.src.llm import load_prompt
from app.ml.src.predict import load_nbq_model
from app.schemas.chat import HealthResponse
from app.services.catalog_service import get_catalog_status, load_products

from app.core.logging_config import setup_logging

setup_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Memuat model NBQ pre-trained, system prompt, dan dummy catalog sekali saat startup."""
    logger.info("Memulai BloomCraft AI Inference Service (env=%s)", settings.APP_ENV)

    app.state.model_loaded = False
    app.state.prompt_loaded = False
    app.state.catalog_count = 0
    app.state.unique_ids_valid = False
    app.state.session_message_counts = {}

    try:
        app.state.nbq_model = load_nbq_model(settings.NBQ_MODEL_PATH)
        app.state.model_loaded = True
        logger.info("Model NBQ berhasil dimuat dari %s", settings.NBQ_MODEL_PATH)

        app.state.prompt_text = load_prompt(settings.LLM_PROMPT_PATH, force_reload=True)
        app.state.prompt_loaded = bool(app.state.prompt_text.strip())
        logger.info("System prompt berhasil dimuat dari %s", settings.LLM_PROMPT_PATH)

        app.state.catalog_products = load_products(settings.DUMMY_PRODUCTS_PATH, force_reload=True)
        catalog_meta = get_catalog_status()
        app.state.catalog_count = catalog_meta["catalog_count"]
        app.state.unique_ids_valid = catalog_meta["unique_ids_valid"]
        logger.info(
            "Dummy dataset produk dimuat: %s item (unique_ids_valid=%s)",
            app.state.catalog_count,
            app.state.unique_ids_valid,
        )
    except Exception:
        logger.exception("Gagal memuat artefak startup BloomCraft AI")
        raise

    yield

    logger.info("BloomCraft AI Inference Service dihentikan")


app = FastAPI(
    title="BloomCraft AI Service",
    description="API inferensi chatbot rekomendasi buket bunga Kembang Berseri (Inference-Only)",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api/v1", tags=["Chat"])


@app.get("/")
def home():
    return {
        "success": True,
        "message": "BloomCraft AI Inference Service is running",
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    model_loaded = bool(getattr(request.app.state, "model_loaded", False))
    prompt_loaded = bool(getattr(request.app.state, "prompt_loaded", False))
    catalog_count = int(getattr(request.app.state, "catalog_count", 0))
    unique_ids_valid = bool(getattr(request.app.state, "unique_ids_valid", False))

    is_healthy = model_loaded and prompt_loaded and catalog_count > 0 and unique_ids_valid
    return HealthResponse(
        success=is_healthy,
        status="healthy" if is_healthy else "unhealthy",
        service="BloomCraft AI",
        model_loaded=model_loaded,
        prompt_loaded=prompt_loaded,
        catalog_count=catalog_count,
        unique_ids_valid=unique_ids_valid,
    )


@app.get("/dataset")
def list_dataset(request: Request):
    products = getattr(request.app.state, "catalog_products", None) or load_products()
    return {
        "success": True,
        "total_produk": len(products),
        "produk": products,
    }
