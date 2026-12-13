"""Skema Pydantic v2 untuk request, response, CTA, dan health check BloomCraft AI."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings


class SlotsRequest(BaseModel):
    acara: Optional[str] = None
    anggaran: Optional[Any] = None
    warna: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Pesan dari pengguna")
    slots: SlotsRequest = Field(default_factory=SlotsRequest)
    sessionId: Optional[str] = Field(
        default=None,
        description="ID sesi opsional untuk pelacakan batas giliran percakapan",
    )
    turnCount: Optional[int] = Field(
        default=None,
        ge=0,
        description="Jumlah giliran percakapan sebelumnya (opsional)",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Pesan tidak boleh kosong")
        max_len = settings.MAX_MESSAGE_LENGTH
        if len(stripped) > max_len:
            raise ValueError(
                f"Pesan terlalu panjang (maksimal {max_len} karakter)."
            )
        return value


class SelectionRequest(BaseModel):
    field: str
    value: Any
    slots: SlotsRequest = Field(default_factory=SlotsRequest)
    sessionId: Optional[str] = None


class SlotsResponse(BaseModel):
    acara: Optional[str] = None
    anggaran: Optional[int] = None
    warna: Optional[str] = None


class WhatsAppCta(BaseModel):
    enabled: bool
    label: str
    templateMessage: Optional[str] = None
    prefilledUrl: Optional[str] = None


class CanvasBuilderCta(BaseModel):
    enabled: bool
    label: str
    actionRoute: Optional[str] = None
    initialConfig: Dict[str, Any] = Field(default_factory=dict)


class CtaSchema(BaseModel):
    whatsapp: WhatsAppCta
    canvasBuilder: CanvasBuilderCta


class ChatDataResponse(BaseModel):
    """Payload data utama untuk endpoint /api/v1/chat dan /api/v1/selection.

    Catatan desain kompatibilitas:
    - Field inti respons UI ditempatkan di awal (`replyText`, `suggestedFollowUps`,
      `recommendedProductIds`, `cta`) sesuai kontrak tampilan frontend.
    - Field `nextAction` dan `slots` tetap dipertahankan secara eksplisit agar
      alur percakapan multi-giliran (stateless client state) dan koleksi uji
      Postman (`TC-01` s.d. `TC-11`) tetap kompatibel.
    """

    replyText: str
    suggestedFollowUps: List[str] = Field(default_factory=list)
    recommendedProductIds: List[str] = Field(default_factory=list)
    cta: CtaSchema
    nextAction: str
    slots: SlotsResponse


class ChatResponse(BaseModel):
    success: bool = True
    message: str = "Respons AI berhasil dibuat"
    data: ChatDataResponse


class HealthResponse(BaseModel):
    success: bool
    status: str
    service: str
    model_loaded: bool
    prompt_loaded: bool
    catalog_count: int
    unique_ids_valid: bool
    catalog_source: str = "fallback_local"
