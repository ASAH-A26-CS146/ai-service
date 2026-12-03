import sys
import logging
import re
from pathlib import Path

# ==========================================
# 1. IMPORT AE-1
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
AE1_DIR = BASE_DIR / "ai-ae-1"

if str(AE1_DIR) not in sys.path:
    sys.path.insert(0, str(AE1_DIR))

import src.llm as llm
from src.llm import pahami_pesan, gabung_state
from src.predict import prediksi_nbq

# Menghilangkan jeda LLM pada proses AE-2
llm.JEDA_DETIK = 0


# ==========================================
# 2. IMPORT SERVICE AE-2
# ==========================================

from ai_ae_2.services.catalog_service import recommend_products
from ai_ae_2.services.cta_builder import build_cta


logger = logging.getLogger(__name__)


# ==========================================
# 3. KONFIGURASI STATE
# ==========================================

def buat_state_kosong():
    return {
        "acara": None,
        "anggaran": None,
        "warna": None
    }

# ==========================================
# DETEKSI SAPAAN
# ==========================================

def apakah_sapaan_saja(teks):
    teks = teks.lower().strip()
    teks = re.sub(r"[!.,?]+", "", teks)
    teks = re.sub(r"\s+", " ", teks)

    daftar_sapaan = [
        "halo",
        "hai",
        "hi",
        "hello",
        "hey",
        "selamat pagi",
        "selamat siang",
        "selamat sore",
        "selamat malam",
        "halo selamat pagi",
        "halo selamat siang",
        "halo selamat sore",
        "halo selamat malam",
        "hai selamat pagi",
        "hai selamat siang",
        "hai selamat sore",
        "hai selamat malam"
    ]

    return teks in daftar_sapaan

def slot_lengkap(slots):
    return all(
        slots.get(field) is not None
        for field in ["acara", "anggaran", "warna"]
    )


# ==========================================
# 4. JAWABAN CADANGAN
# ==========================================

def buat_jawaban_cadangan(next_action):

    jawaban = {
        "tanya_acara":
            "Buket ini ingin digunakan untuk acara apa?",

        "tanya_anggaran":
            "Berapa kisaran anggaran yang kamu siapkan?",

        "tanya_warna":
            "Warna buket seperti apa yang kamu inginkan?",

        "tampilkan_rekomendasi":
            "Berikut rekomendasi buket yang tersedia untuk kamu.",

        "arahkan_ke_whatsapp":
            "Untuk informasi lebih lanjut, silakan hubungi admin kami melalui WhatsApp.",

        "di_luar_konteks":
            "Maaf, saya hanya dapat membantu pertanyaan seputar pemilihan buket bunga."
    }

    return jawaban.get(
        next_action,
        "Maaf, bisa dijelaskan kembali kebutuhan buket yang kamu inginkan?"
    )


# ==========================================
# 5. MENENTUKAN NEXT ACTION
# ==========================================


def tentukan_next_action(teks, hasil_llm, slots):

    # Jika pelanggan hanya menyapa
    if hasil_llm.get("intent") == "sapaan":
        return "tanya_acara", 1.0

    # Jika pertanyaan di luar konteks
    if hasil_llm.get("intent") == "di_luar_konteks":
        return "di_luar_konteks", 1.0

    # Jika pelanggan meminta kustomisasi
    if apakah_minta_kustomisasi(teks):
        return "kustomisasi_buket", 1.0

    # NBQ menentukan langkah selanjutnya
    hasil_nbq = prediksi_nbq(
        teks,
        acara_terisi=slots["acara"] is not None,
        anggaran_terisi=slots["anggaran"] is not None,
        warna_terisi=slots["warna"] is not None
    )

    next_action = hasil_nbq["next_action"]
    confidence = hasil_nbq["confidence"]

    # Jika seluruh slot sudah terisi,
    # jangan meminta informasi yang sama kembali.
    if slot_lengkap(slots) and next_action in [
        "tanya_acara",
        "tanya_anggaran",
        "tanya_warna"
    ]:
        next_action = "tampilkan_rekomendasi"

    return next_action, confidence


# ==========================================
# 6. MEMBUAT FOLLOW-UP
# ==========================================

def buat_suggested_followups(next_action):

    followups = {
        "tanya_acara": [
            "Untuk wisuda",
            "Untuk ulang tahun",
            "Untuk anniversary"
        ],

        "tanya_anggaran": [
            "Di bawah Rp100.000",
            "Rp100.000 - Rp150.000",
            "Rp150.000 - Rp200.000"
        ],

        "tanya_warna": [
            "Merah",
            "Putih",
            "Pink"
        ],

        "tampilkan_rekomendasi": [
            "Saya ingin melihat pilihan lainnya",
            "Saya ingin kustomisasi buket"
        ],

        "arahkan_ke_whatsapp": [
            "Hubungi admin"
        ]
    }

    return followups.get(next_action, [])


# ==========================================
# 7. MENGENALI PERMINTAAN KUSTOMISASI
# ==========================================

def apakah_minta_kustomisasi(teks):

    kata_kunci = [
        "custom",
        "kustom",
        "kustomisasi",
        "ubah desain",
        "ubah warna",
        "buat sendiri",
        "desain sendiri"
    ]

    teks = teks.lower()

    return any(
        kata in teks
        for kata in kata_kunci
    )


# ==========================================
# 8. PROSES CHAT UTAMA
# ==========================================


def proses_chat(message, slots_lama=None):

    # Memastikan state tersedia
    slots_lama = slots_lama or buat_state_kosong()

    # Langkah 1: Memahami pesan pelanggan
    if apakah_sapaan_saja(message):
        hasil_llm = {
            "intent": "sapaan",
            "acara": None,
            "anggaran": None,
            "warna": None,
            "jawaban": (
                "Halo! Selamat datang di Kembang Berseri. "
                "Buket ini ingin digunakan untuk acara apa?"
            )
        }

    else:
        hasil_llm = pahami_pesan(
            message,
            slots_lama
        )

    # Log hasil ekstraksi LLM dan state lama
    logger.info("HASIL LLM: %s", hasil_llm)
    logger.info("STATE LAMA: %s", slots_lama)

    # Log jika Gemini mengalami kegagalan
    if hasil_llm.get("error"):
        logger.warning(
            "LLM fallback: %s",
            hasil_llm["error"]
        )

    # Langkah 2: Menggabungkan state lama dan informasi baru
    slots_baru = gabung_state(
        slots_lama,
        hasil_llm
    )

    logger.info("STATE BARU: %s", slots_baru)

    # Langkah 3: NBQ menentukan next action
    next_action, confidence = tentukan_next_action(
        message,
        hasil_llm,
        slots_baru
    )

    # Langkah 4: Mengambil rekomendasi produk
    rekomendasi = []

    if next_action == "tampilkan_rekomendasi":
        rekomendasi = recommend_products(slots_baru)

    # Mengambil ID dan nama produk pertama
    recommended_product_ids = [
        str(produk["id"])
        for produk in rekomendasi
    ]

    base_product_id = (
        recommended_product_ids[0]
        if recommended_product_ids
        else None
    )

    product_name = (
        rekomendasi[0]["nama_buket"]
        if rekomendasi
        else None
    )

    # Langkah 5: Menentukan teks jawaban
    reply_text = str(
        hasil_llm.get("jawaban") or ""
    ).strip()

    if next_action == "tampilkan_rekomendasi":
        if rekomendasi:
            reply_text = (
                f"Saya menemukan {len(rekomendasi)} buket "
                "yang dapat kamu pertimbangkan."
            )
        else:
            reply_text = (
                "Maaf, saat ini belum ada buket yang tersedia."
            )

    elif not reply_text:
        reply_text = buat_jawaban_cadangan(next_action)

    # Langkah 6: Membuat CTA
    customization_requested = apakah_minta_kustomisasi(
        message
    )

    cta = build_cta(
        slots=slots_baru,
        next_action=next_action,
        base_product_id=base_product_id,
        product_name=product_name,
        customization_requested=customization_requested
    )

    # Langkah 7: Membentuk response sesuai kontrak Kadek
    response = {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "nextAction": next_action,
            "slots": slots_baru,
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(
                next_action
            ),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta
        }
    }

    return response


# ==========================================
# 9. PROSES PILIHAN POP-UP
# ==========================================

def proses_selection(field, value, slots_lama=None):

    slots = dict(
        slots_lama or buat_state_kosong()
    )

    if field not in ["acara", "anggaran", "warna"]:
        raise ValueError(
            "Field harus acara, anggaran, atau warna"
        )

    # Memperbarui slot berdasarkan pilihan pelanggan
    slots[field] = value

    # Teks representasi pilihan untuk NBQ
    teks_pilihan = {
        "acara": f"Saya memilih acara {value}",
        "anggaran": f"Anggaran saya {value}",
        "warna": f"Saya memilih warna {value}"
    }[field]

    # NBQ menentukan langkah berikutnya
    hasil_nbq = prediksi_nbq(
        teks_pilihan,
        acara_terisi=slots["acara"] is not None,
        anggaran_terisi=slots["anggaran"] is not None,
        warna_terisi=slots["warna"] is not None
    )

    next_action = hasil_nbq["next_action"]
    confidence = hasil_nbq["confidence"]

    # Jika seluruh slot telah terisi,
    # langsung tampilkan rekomendasi
    if slot_lengkap(slots) and next_action in [
        "tanya_acara",
        "tanya_anggaran",
        "tanya_warna"
    ]:
        next_action = "tampilkan_rekomendasi"

    # Mengambil rekomendasi jika diperlukan
    rekomendasi = []

    if next_action == "tampilkan_rekomendasi":
        rekomendasi = recommend_products(slots)

    recommended_product_ids = [
        str(produk["id"])
        for produk in rekomendasi
    ]

    base_product_id = (
        recommended_product_ids[0]
        if recommended_product_ids
        else None
    )

    product_name = (
        rekomendasi[0]["nama_buket"]
        if rekomendasi
        else None
    )

    if next_action == "tampilkan_rekomendasi":
        if rekomendasi:
            reply_text = (
                f"Saya menemukan {len(rekomendasi)} buket "
                "yang dapat kamu pertimbangkan."
            )
        else:
            reply_text = (
                "Maaf, saat ini belum ada buket yang tersedia."
            )
    else:
        reply_text = buat_jawaban_cadangan(next_action)

    # Membuat CTA
    cta = build_cta(
        slots=slots,
        next_action=next_action,
        base_product_id=base_product_id,
        product_name=product_name
    )

    return {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "nextAction": next_action,
            "slots": slots,
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(
                next_action
            ),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta
        }
    }
