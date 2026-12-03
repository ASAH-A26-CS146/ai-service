
from typing import Optional, List, Any
from pydantic import BaseModel, Field


# ==========================================
# REQUEST SCHEMA
# ==========================================

class SlotsRequest(BaseModel):
    acara: Optional[str] = None
    anggaran: Optional[int] = None
    warna: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        description="Pesan dari pengguna"
    )
    slots: SlotsRequest = Field(
        default_factory=SlotsRequest
    )


class SelectionRequest(BaseModel):
    field: str
    value: Any
    slots: SlotsRequest = Field(
        default_factory=SlotsRequest
    )


# ==========================================
# RESPONSE SCHEMA
# ==========================================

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
    initialConfig: dict = Field(default_factory=dict)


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
