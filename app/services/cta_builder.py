"""Pembangun CTA WhatsApp (integrasi dinamis /api/v1/settings + cache TTL) dan 2D Bouquet Builder."""

import logging
import re
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import quote

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

_cache_lock = threading.Lock()
_whatsapp_cache: Dict[str, Any] = {
    "number": None,
    "fetched_at": 0.0,
}


def clear_store_settings_cache() -> None:
    """Mengosongkan cache nomor WhatsApp toko (berguna untuk pengujian otomatis)."""
    with _cache_lock:
        _whatsapp_cache["number"] = None
        _whatsapp_cache["fetched_at"] = 0.0


def normalize_whatsapp_number(raw_number: Optional[Any]) -> Optional[str]:
    """Membersihkan karakter non-digit dan mengonversi awalan '0' menjadi kode negara '62'."""
    if not raw_number or not isinstance(raw_number, (str, int)):
        return None
    digits = re.sub(r"\D", "", str(raw_number))
    if not digits:
        return None
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    # Pastikan minimal panjang nomor telepon valid (menghindari placeholder seperti '628XXXXXXXXXX')
    if len(digits) < 8:
        return None
    return digits


def _extract_whatsapp_from_payload(payload: Any) -> Optional[str]:
    """Mengekstrak data.storeProfile.whatsappNumber secara aman dari payload JSON settings."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    store_profile = data.get("storeProfile")
    if not isinstance(store_profile, dict):
        return None
    return normalize_whatsapp_number(store_profile.get("whatsappNumber"))


def _fetch_store_whatsapp_number() -> Optional[str]:
    """Mengambil nomor WhatsApp toko dari endpoint STORE_SETTINGS_URL dengan timeout singkat."""
    url = settings.STORE_SETTINGS_URL
    if not url:
        return None

    try:
        response = httpx.get(
            url,
            headers={"Accept": "application/json"},
            timeout=settings.STORE_SETTINGS_TIMEOUT_SECONDS,
        )
        if response.status_code != 200:
            logger.warning(
                "Endpoint settings mengembalikan status non-200: %s",
                response.status_code,
            )
            return None

        payload = response.json()
        number = _extract_whatsapp_from_payload(payload)
        if not number:
            logger.warning(
                "Field data.storeProfile.whatsappNumber kosong atau tidak valid pada respons settings"
            )
            return None
        return number
    except Exception as exc:
        logger.warning(
            "Gagal mengambil nomor WhatsApp dari %s (%s: %s)",
            url,
            type(exc).__name__,
            str(exc)[:150],
        )
        return None


def get_store_whatsapp_number() -> Optional[str]:
    """Mengembalikan nomor WhatsApp toko dengan cache ber-TTL dan fallback berlapis.

    Urutan resolusi:
    1. Cache memori yang masih dalam masa TTL.
    2. Fetch langsung ke GET STORE_SETTINGS_URL.
    3. Cache terakhir (stale cache) jika fetch baru gagal.
    4. Fallback WHATSAPP_FALLBACK_NUMBER dari konfigurasi .env / Settings.
    5. None jika seluruh sumber kosong atau tidak valid.
    """
    now = time.monotonic()
    ttl = max(0, int(settings.STORE_SETTINGS_CACHE_TTL_SECONDS))

    with _cache_lock:
        cached_number = _whatsapp_cache["number"]
        fetched_at = _whatsapp_cache["fetched_at"]
        if cached_number and (now - fetched_at) < ttl:
            return cached_number

    fetched_number = _fetch_store_whatsapp_number()
    if fetched_number:
        with _cache_lock:
            _whatsapp_cache["number"] = fetched_number
            _whatsapp_cache["fetched_at"] = time.monotonic()
        return fetched_number

    with _cache_lock:
        stale_number = _whatsapp_cache["number"]
    if stale_number:
        logger.info("Menggunakan cache terakhir nomor WhatsApp toko sebagai fallback")
        return stale_number

    env_fallback = normalize_whatsapp_number(settings.WHATSAPP_FALLBACK_NUMBER)
    if env_fallback:
        logger.info("Menggunakan WHATSAPP_FALLBACK_NUMBER dari konfigurasi sebagai fallback")
        return env_fallback

    return None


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
    """Menyusun CTA WhatsApp dengan nomor dinamis dari settings dan URL-encoding aman."""
    eligible_actions = {"arahkan_ke_whatsapp", "tampilkan_rekomendasi"}
    should_enable = (
        next_action in eligible_actions
        or (explicit_admin_request and next_action != "di_luar_konteks")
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

    phone_number = get_store_whatsapp_number() if should_enable else None
    enabled = should_enable and bool(phone_number)
    prefilled_url = (
        f"https://wa.me/{phone_number}?text={quote(template_message, safe='')}"
        if enabled and phone_number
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
    """Menyusun CTA 2D Bouquet Builder dengan aturan pemicuan dan initialConfig."""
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
        "label": "Kustomisasi di 2D Bouquet Builder",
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
