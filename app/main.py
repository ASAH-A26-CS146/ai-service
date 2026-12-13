"""Entry point FastAPI Inference-Only BloomCraft AI dengan lifespan caching."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.chat import router as chat_router
from app.core.config import settings
from app.ml.src.llm import load_prompt
from app.ml.src.predict import load_nbq_model
from app.schemas.chat import HealthResponse
from app.services.catalog_service import get_catalog_status, load_products
from app.services.rate_limiter import (
    check_chat_rate_limit,
    check_selection_rate_limit,
    extract_client_ip,
)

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

    try:
        app.state.nbq_model = load_nbq_model(settings.NBQ_MODEL_PATH)
        app.state.model_loaded = True
        logger.info("Model NBQ berhasil dimuat dari %s", settings.NBQ_MODEL_PATH)

        app.state.prompt_text = load_prompt(settings.LLM_PROMPT_PATH, force_reload=True)
        app.state.prompt_loaded = bool(app.state.prompt_text.strip())
        logger.info("System prompt berhasil dimuat dari %s", settings.LLM_PROMPT_PATH)

        app.state.catalog_products = load_products(force_reload=True)
        catalog_meta = get_catalog_status()
        app.state.catalog_count = catalog_meta["catalog_count"]
        app.state.unique_ids_valid = catalog_meta["unique_ids_valid"]
        logger.info(
            "Katalog produk dimuat: %s item (source=%s, unique_ids_valid=%s)",
            app.state.catalog_count,
            catalog_meta.get("catalog_source", "fallback_local"),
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

cors_origins = settings.cors_origins_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Authorization", "Content-Type"],
)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Membatasi frekuensi request per IP pada endpoint publik /api/v1/chat dan /api/v1/selection."""
    if request.method == "POST":
        path = request.url.path.rstrip("/")
        client_host = request.client.host if request.client else None
        client_ip = extract_client_ip(request.headers, fallback_host=client_host)

        if path == "/api/v1/chat":
            allowed, retry_after = check_chat_rate_limit(client_ip)
            if not allowed:
                logger.warning(
                    "Rate limit /api/v1/chat terlampaui (ip=%s, retry_after=%ds)",
                    client_ip,
                    retry_after,
                )
                pesan = (
                    "Permintaan terlalu banyak dalam waktu singkat. "
                    f"Silakan tunggu sekitar {retry_after} detik lalu coba lagi, "
                    "atau langsung hubungi admin Kembang Berseri melalui WhatsApp."
                )
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"success": False, "message": pesan, "detail": pesan},
                )
        elif path == "/api/v1/selection":
            allowed, retry_after = check_selection_rate_limit(client_ip)
            if not allowed:
                logger.warning(
                    "Rate limit /api/v1/selection terlampaui (ip=%s, retry_after=%ds)",
                    client_ip,
                    retry_after,
                )
                pesan = (
                    "Terlalu banyak pilihan dikirim dalam waktu singkat. "
                    f"Silakan tunggu sekitar {retry_after} detik sebelum mencoba kembali."
                )
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"success": False, "message": pesan, "detail": pesan},
                )

    return await call_next(request)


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
    catalog_meta = get_catalog_status()
    catalog_count = int(catalog_meta.get("catalog_count", 0))
    unique_ids_valid = bool(catalog_meta.get("unique_ids_valid", False))
    catalog_source = str(catalog_meta.get("catalog_source", "fallback_local"))

    is_healthy = model_loaded and prompt_loaded and catalog_count > 0 and unique_ids_valid
    return HealthResponse(
        success=is_healthy,
        status="healthy" if is_healthy else "unhealthy",
        service="BloomCraft AI",
        model_loaded=model_loaded,
        prompt_loaded=prompt_loaded,
        catalog_count=catalog_count,
        unique_ids_valid=unique_ids_valid,
        catalog_source=catalog_source,
    )


@app.get("/dataset")
def list_dataset(request: Request):
    products = load_products()
    catalog_meta = get_catalog_status()
    return {
        "success": True,
        "catalog_source": catalog_meta.get("catalog_source", "fallback_local"),
        "total_produk": len(products),
        "produk": products,
    }
