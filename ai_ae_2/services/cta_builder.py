
from urllib.parse import quote

from ai_ae_2.core.config import settings


# ==========================================
# WHATSAPP CTA
# ==========================================

def build_whatsapp_cta(
    slots,
    next_action,
    product_name=None
):
    eligible_actions = [
        "arahkan_ke_whatsapp",
        "tampilkan_rekomendasi"
    ]

    phone_number = "".join(
        char for char in settings.WHATSAPP_BUSINESS_NUMBER
        if char.isdigit()
    )

    enabled = (
        next_action in eligible_actions
        and bool(phone_number)
    )

    message = (
        "Halo, saya tertarik dengan buket bunga "
        "dari Kembang Berseri.\n\n"
        f"Acara: {slots.get('acara') or '-'}\n"
        f"Anggaran: {slots.get('anggaran') or '-'}\n"
        f"Warna: {slots.get('warna') or '-'}"
    )

    if product_name:
        message += f"\nProduk pilihan: {product_name}"

    prefilled_url = (
        f"https://wa.me/{phone_number}?text={quote(message)}"
        if enabled
        else None
    )

    return {
        "enabled": enabled,
        "label": "Hubungi Admin via WhatsApp",
        "templateMessage": message,
        "prefilledUrl": prefilled_url
    }


# ==========================================
# CANVAS BUILDER CTA
# ==========================================

def build_canvas_builder_cta(
    slots,
    next_action,
    base_product_id=None,
    customization_requested=False
):
    enabled = (
        next_action == "tampilkan_rekomendasi"
        or customization_requested
    )

    initial_config = {
        "occasion": slots.get("acara"),
        "colorPalette": slots.get("warna"),
        "maxBudget": slots.get("anggaran"),
        "baseProductId": base_product_id
    }

    return {
        "enabled": enabled,
        "label": "Kustomisasi Buket",
        "actionRoute": "/builder" if enabled else None,
        "initialConfig": initial_config
    }


# ==========================================
# MEMBENTUK SELURUH CTA
# ==========================================

def build_cta(
    slots,
    next_action,
    base_product_id=None,
    product_name=None,
    customization_requested=False
):
    return {
        "whatsapp": build_whatsapp_cta(
            slots=slots,
            next_action=next_action,
            product_name=product_name
        ),

        "canvasBuilder": build_canvas_builder_cta(
            slots=slots,
            next_action=next_action,
            base_product_id=base_product_id,
            customization_requested=customization_requested
        )
    }
