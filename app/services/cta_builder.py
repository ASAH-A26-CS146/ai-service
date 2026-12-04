"""Pembangun CTA WhatsApp dan 2D Canvas Builder sesuai kontrak BloomCraft AI."""

from typing import Any, Dict, Optional
from urllib.parse import quote

from app.core.config import settings


def _format_rupiah(amount: Optional[int]) -> str:
    if not amount:
        return ""
    return f"Rp {int(amount):,}".replace(",", ".")


def build_whatsapp_cta(
    slots: Dict[str, Any],
    next_action: str,
    product_name: Optional[str] = None,
    explicit_admin_request: bool = False,
) -> Dict[str, Any]:
    """Menyusun CTA WhatsApp dengan URL-encoding aman pada templateMessage."""
    eligible_actions = {"arahkan_ke_whatsapp", "tampilkan_rekomendasi"}
    phone_number = "".join(c for c in settings.WHATSAPP_BUSINESS_NUMBER if c.isdigit())

    enabled = (
        (next_action in eligible_actions or (explicit_admin_request and next_action != "di_luar_konteks"))
        and bool(phone_number)
    )

    acara = slots.get("acara")
    anggaran = slots.get("anggaran")
    warna = slots.get("warna")

    if product_name and acara:
        parts = [
            f"Halo Kembang Berseri, saya tertarik memesan buket {product_name}",
            f"untuk acara {acara}",
        ]
        if warna:
            parts.append(f"dengan nuansa warna {warna}")
        if anggaran:
            parts.append(f"dan estimasi budget sekitar {_format_rupiah(anggaran)}")
        template_message = " ".join(parts) + ". Apakah tersedia?"
    elif any([acara, anggaran, warna]):
        details = []
        if acara:
            details.append(f"acara {acara}")
        if warna:
            details.append(f"nuansa warna {warna}")
        if anggaran:
            details.append(f"estimasi budget {_format_rupiah(anggaran)}")
        template_message = (
            f"{settings.WHATSAPP_DEFAULT_GREETING} Kebutuhan saya: {', '.join(details)}. "
            "Mohon dibantu ya kak."
        )
    else:
        template_message = (
            f"{settings.WHATSAPP_DEFAULT_GREETING} "
            "Saya ingin berkonsultasi mengenai pemesanan atau layanan pengiriman."
        )

    prefilled_url = (
        f"https://wa.me/{phone_number}?text={quote(template_message)}"
        if enabled
        else None
    )

    return {
        "enabled": enabled,
        "label": "Pesan Langsung via WhatsApp",
        "templateMessage": template_message,
        "prefilledUrl": prefilled_url,
    }


def build_canvas_builder_cta(
    slots: Dict[str, Any],
    next_action: str,
    base_product_id: Optional[str] = None,
    customization_requested: bool = False,
) -> Dict[str, Any]:
    """Menyusun CTA 2D Canvas Builder dengan aturan pemicuan dan initialConfig."""
    has_context = any(
        slots.get(k) is not None for k in ("acara", "anggaran", "warna")
    ) or base_product_id is not None

    enabled = (
        next_action != "di_luar_konteks"
        and (
            next_action == "tampilkan_rekomendasi"
            or (customization_requested and has_context)
        )
    )

    initial_config = {
        "occasion": slots.get("acara"),
        "colorPalette": slots.get("warna"),
        "maxBudget": slots.get("anggaran"),
        "baseProductId": base_product_id,
    }

    return {
        "enabled": enabled,
        "label": "Kustomisasi di 2D Canvas Builder",
        "actionRoute": settings.CANVAS_BUILDER_ROUTE if enabled else None,
        "initialConfig": initial_config,
    }


def build_cta(
    slots: Dict[str, Any],
    next_action: str,
    base_product_id: Optional[str] = None,
    product_name: Optional[str] = None,
    customization_requested: bool = False,
    explicit_admin_request: bool = False,
) -> Dict[str, Any]:
    """Membentuk objek lengkap cta.whatsapp dan cta.canvasBuilder."""
    return {
        "whatsapp": build_whatsapp_cta(
            slots=slots,
            next_action=next_action,
            product_name=product_name,
            explicit_admin_request=explicit_admin_request,
        ),
        "canvasBuilder": build_canvas_builder_cta(
            slots=slots,
            next_action=next_action,
            base_product_id=base_product_id,
            customization_requested=customization_requested,
        ),
    }
