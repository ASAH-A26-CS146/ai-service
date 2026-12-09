"""Endpoint API v1 untuk inferensi chat dan pemilihan slot BloomCraft AI."""
import logging
import time
from fastapi import APIRouter, HTTPException, Request

import app.ml.src.llm as llm
from app.schemas.chat import ChatRequest, ChatResponse, SelectionRequest
from app.services.catalog_service import normalize_budget
from app.services.orchestrator import proses_chat, proses_selection
from app.core.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)



@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Memproses percakapan pelanggan",
)

def chat_endpoint(payload: ChatRequest, request: Request):
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Pesan tidak boleh kosong")

    # Rate limit: maksimal 20 pesan per sesi
    session_id = payload.session_id
    session_counts = request.app.state.session_message_counts
    current_count = session_counts.get(session_id, 0)

    if current_count >= settings.MAX_MESSAGES_PER_SESSION:
        raise HTTPException(
            status_code=429,
            detail={
                "success": False,
                "message": "Batas pertanyaan per sesi telah tercapai.",
                "session_id": session_id,
                "max_messages": settings.MAX_MESSAGES_PER_SESSION,
                "messages_used": current_count,
            },
        )

    session_counts[session_id] = current_count + 1

    slots = payload.slots.model_dump()
    nbq_model = getattr(request.app.state, "nbq_model", None)
    prompt_text = getattr(request.app.state, "prompt_text", None)
    catalog_products = getattr(request.app.state, "catalog_products", None)

    waktu_mulai = time.perf_counter()

    logger.info(
        "Request chat diterima (session_id=%s, pesan_ke=%d, panjang_pesan=%d)",
        session_id,
        current_count + 1,
        len(message),
    )

    try:
        hasil = proses_chat(
            message=message,
            slots_lama=slots,
            nbq_model=nbq_model,
            prompt_text=prompt_text,
            catalog_products=catalog_products,
        )

        durasi = time.perf_counter() - waktu_mulai
        logger.info(
            "Request chat berhasil diproses (durasi=%.2f detik)",
            durasi,
        )

        return hasil

    except Exception:
        logger.exception("Terjadi kesalahan saat memproses chat")
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada pemrosesan pesan",
        )


@router.post(
    "/selection",
    response_model=ChatResponse,
    summary="Memproses pilihan pop-up pelanggan",
)
def selection_endpoint(payload: SelectionRequest, request: Request):
    field = payload.field
    value = payload.value
    slots = payload.slots.model_dump()

    if field not in ("acara", "anggaran", "warna"):
        raise HTTPException(
            status_code=400,
            detail="Field harus acara, anggaran, atau warna",
        )

    if field == "acara":
        if not isinstance(value, str) or value.strip().lower() not in llm.ACARA_RESMI:
            raise HTTPException(status_code=400, detail="Pilihan acara tidak valid")
        value = value.strip().lower()
    elif field == "anggaran":
        parsed = normalize_budget(value)
        if parsed is None or parsed < 1000:
            raise HTTPException(status_code=400, detail="Anggaran minimal 1000")
        value = parsed
    elif field == "warna":
        if not isinstance(value, str) or not value.strip():
            raise HTTPException(status_code=400, detail="Warna tidak boleh kosong")
        value = value.strip().lower()

    nbq_model = getattr(request.app.state, "nbq_model", None)
    catalog_products = getattr(request.app.state, "catalog_products", None)

    waktu_mulai = time.perf_counter()

    logger.info(
        "Request selection diterima (field=%s, slot_terisi=%s)",
        field,
        [key for key, val in slots.items() if val is not None],
    )

    try:
        hasil = proses_selection(
            field=field,
            value=value,
            slots_lama=slots,
            nbq_model=nbq_model,
            catalog_products=catalog_products,
        )

        durasi = time.perf_counter() - waktu_mulai

        logger.info(
            "Request selection berhasil diproses (field=%s, durasi=%.2f detik)",
            field,
            durasi,
        )

        return hasil

    except Exception:
        logger.exception("Terjadi kesalahan saat memproses selection")
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat memproses pilihan",
        )
