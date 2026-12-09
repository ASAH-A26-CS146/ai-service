"""Skema Pydantic untuk request, response, CTA, dan health check BloomCraft AI."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class SlotsRequest(BaseModel):
    acara: Optional[str] = None
    anggaran: Optional[Any] = None
    warna: Optional[str] = None


class ChatRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        description="ID unik sesi percakapan"
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Pesan dari pengguna"
    )
    slots: SlotsRequest = Field(default_factory=SlotsRequest)

    @field_validator("session_id")
    @classmethod
    def session_id_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Session ID tidak boleh kosong")
        return value.strip()

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Pesan tidak boleh kosong")
        return value

class SelectionRequest(BaseModel):
    field: str
    value: Any
    slots: SlotsRequest = Field(default_factory=SlotsRequest)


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
    nextAction: str
    slots: SlotsResponse
    replyText: str
    suggestedFollowUps: List[str] = Field(default_factory=list)
    recommendedProductIds: List[str] = Field(default_factory=list)
    cta: CtaSchema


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
