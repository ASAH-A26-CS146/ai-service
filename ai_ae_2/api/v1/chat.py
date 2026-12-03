
import logging

from fastapi import APIRouter, HTTPException

from ai_ae_2.schemas.chat import (
    ChatRequest,
    ChatResponse,
    SelectionRequest
)

from ai_ae_2.services.orchestrator import (
    proses_chat,
    proses_selection
)

from ai_ae_2.services.orchestrator import llm


router = APIRouter()
logger = logging.getLogger(__name__)


# ==========================================
# ENDPOINT CHAT
# ==========================================

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Memproses percakapan pelanggan"
)
def chat_endpoint(request: ChatRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Pesan tidak boleh kosong"
        )

    slots = request.slots.model_dump()

    try:
        hasil = proses_chat(
            message=message,
            slots_lama=slots
        )

        return hasil

    except Exception:
        logger.exception(
            "Terjadi kesalahan saat memproses chat"
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada pemrosesan pesan"
        )


# ==========================================
# ENDPOINT SELECTION / PILIHAN POP-UP
# ==========================================

@router.post(
    "/selection",
    response_model=ChatResponse,
    summary="Memproses pilihan pop-up pelanggan"
)
def selection_endpoint(request: SelectionRequest):

    field = request.field
    value = request.value

    slots = request.slots.model_dump()

    # Memastikan field valid
    if field not in ["acara", "anggaran", "warna"]:
        raise HTTPException(
            status_code=400,
            detail="Field harus acara, anggaran, atau warna"
        )

    # ======================================
    # VALIDASI ACARA
    # ======================================

    if field == "acara":

        if not isinstance(value, str):
            raise HTTPException(
                status_code=400,
                detail="Acara harus berupa teks"
            )

        value = value.strip().lower()

        if value not in llm.ACARA_RESMI:
            raise HTTPException(
                status_code=400,
                detail="Pilihan acara tidak valid"
            )

    # ======================================
    # VALIDASI ANGGARAN
    # ======================================

    elif field == "anggaran":

        if isinstance(value, bool):
            raise HTTPException(
                status_code=400,
                detail="Anggaran harus berupa angka"
            )

        try:
            value = int(value)

            if value < 1000:
                raise ValueError

        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400,
                detail="Anggaran minimal 1000"
            )

    # ======================================
    # VALIDASI WARNA
    # ======================================

    elif field == "warna":

        if not isinstance(value, str) or not value.strip():
            raise HTTPException(
                status_code=400,
                detail="Warna tidak boleh kosong"
            )

        value = value.strip().lower()

    # ======================================
    # PROSES PILIHAN
    # ======================================

    try:
        hasil = proses_selection(
            field=field,
            value=value,
            slots_lama=slots
        )

        return hasil

    except Exception:
        logger.exception(
            "Terjadi kesalahan saat memproses selection"
        )

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat memproses pilihan"
        )
