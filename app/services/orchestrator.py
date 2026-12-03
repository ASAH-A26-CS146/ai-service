"""Orkestrator utama inferensi BloomCraft AI (pahami_pesan -> gabung_state -> prediksi_nbq -> katalog & CTA)."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import app.ml.src.llm as llm
from app.ml.src.llm import gabung_state, pahami_pesan
from app.ml.src.predict import prediksi_nbq
from app.services.catalog_service import (
    get_product_by_id,
    normalize_budget,
    recommend_products,
)
from app.services.cta_builder import build_cta

# Nonaktifkan jeda rate-limit notebook pada server inferensi FastAPI
llm.JEDA_DETIK = 0

logger = logging.getLogger(__name__)

NBQ_SLOT_QUESTIONS = {"tanya_acara", "tanya_anggaran", "tanya_warna"}


def buat_state_kosong() -> Dict[str, Any]:
    return {"acara": None, "anggaran": None, "warna": None}


def _normalize_session_slots(slots: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = buat_state_kosong()
    if not slots:
        return base

    acara = slots.get("acara")
    base["acara"] = str(acara).strip().lower() if acara and str(acara).strip() else None

    base["anggaran"] = normalize_budget(slots.get("anggaran"))

    warna = slots.get("warna")
    base["warna"] = str(warna).strip().lower() if warna and str(warna).strip() else None
    return base


def apakah_sapaan_saja(teks: str) -> bool:
    cleaned = teks.lower().strip()
    cleaned = re.sub(r"[!.,?]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    daftar_sapaan = {
        "halo",
        "hai",
        "hi",
        "hello",
        "hey",
        "permisi",
        "assalamualaikum",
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
        "hai selamat malam",
    }
    return cleaned in daftar_sapaan


def slot_lengkap(slots: Dict[str, Any]) -> bool:
    return all(slots.get(field) is not None for field in ("acara", "anggaran", "warna"))


def apakah_minta_kustomisasi(teks: str) -> bool:
    kata_kunci = (
        "custom",
        "kustom",
        "kustomisasi",
        "ubah desain",
        "ubah warna",
        "buat sendiri",
        "desain sendiri",
        "pilih sendiri",
        "rangkai sendiri",
        "merangkai sendiri",
        "wrapping",
        "kertas pembungkus",
        "jenis bunga",
        "modifikasi",
    )
    lowered = teks.lower()
    return any(kata in lowered for kata in kata_kunci)


def apakah_minta_admin(teks: str) -> bool:
    kata_kunci = (
        "hubungi admin",
        "chat admin",
        "kontak admin",
        "whatsapp",
        "wa admin",
        "nomor wa",
    )
    lowered = teks.lower()
    return any(kata in lowered for kata in kata_kunci)


def buat_jawaban_cadangan(next_action: str) -> str:
    jawaban = {
        "tanya_acara": "Halo! Buket bunganya ingin digunakan untuk acara atau momen apa?",
        "tanya_anggaran": "Baik, kisaran anggaran yang disiapkan sekitar berapa ya kak?",
        "tanya_warna": "Baik, nuansa atau warna buket seperti apa yang diinginkan?",
        "tampilkan_rekomendasi": "Berikut rekomendasi buket yang paling cocok dengan preferensi kamu.",
        "arahkan_ke_whatsapp": (
            "Untuk pertanyaan operasional, pengiriman khusus, atau pemesanan custom lebih lanjut, "
            "silakan lanjutkan bersama admin kami melalui WhatsApp."
        ),
        "di_luar_konteks": (
            "Maaf, saya adalah asisten virtual toko bunga Kembang Berseri yang hanya dapat "
            "membantu seputar pemilihan dan pemesanan buket bunga."
        ),
    }
    return jawaban.get(
        next_action,
        "Maaf, bisa dijelaskan kembali kebutuhan buket yang kamu inginkan?",
    )


def buat_suggested_followups(next_action: str) -> List[str]:
    followups = {
        "tanya_acara": [
            "Untuk acara wisuda",
            "Untuk ulang tahun",
            "Untuk anniversary",
        ],
        "tanya_anggaran": [
            "Budget sekitar Rp 150.000",
            "Budget sekitar Rp 200.000",
            "Budget sekitar Rp 300.000",
        ],
        "tanya_warna": [
            "Nuansa pastel lembut",
            "Warna cerah ceria",
            "Warna bebas saja",
        ],
        "tampilkan_rekomendasi": [
            "Bisa ditambahkan kartu ucapan?",
            "Berapa lama proses pembuatannya?",
            "Lihat pilihan warna lainnya",
        ],
        "arahkan_ke_whatsapp": [
            "Lanjut chat admin via WhatsApp",
            "Tanyakan estimasi ongkir",
            "Kembali pilih buket katalog",
        ],
        "di_luar_konteks": [
            "Cari buket untuk wisuda",
            "Lihat rekomendasi buket ulang tahun",
        ],
    }
    return followups.get(next_action, [])[:3]


def tentukan_next_action(
    teks: str,
    hasil_llm: Dict[str, Any],
    slots: Dict[str, Any],
    nbq_model: Any = None,
) -> Tuple[str, float]:
    """Menentukan nextAction menggunakan model NBQ dengan guard sapaan/di_luar_konteks dan slot override."""
    if hasil_llm.get("intent") == "sapaan":
        return "tanya_acara", 1.0

    if hasil_llm.get("intent") == "di_luar_konteks":
        return "di_luar_konteks", 1.0

    hasil_nbq = prediksi_nbq(
        teks,
        acara_terisi=slots["acara"] is not None,
        anggaran_terisi=slots["anggaran"] is not None,
        warna_terisi=slots["warna"] is not None,
        model=nbq_model,
    )

    next_action = hasil_nbq["next_action"]
    confidence = hasil_nbq["confidence"]

    # Override ke tampilkan_rekomendasi jika ketiga slot sudah terisi lengkap
    if slot_lengkap(slots) and next_action in NBQ_SLOT_QUESTIONS:
        next_action = "tampilkan_rekomendasi"

    return next_action, confidence


def _format_rp(amount: Optional[int]) -> str:
    if not amount:
        return ""
    return f"Rp {int(amount):,}".replace(",", ".")


def _susun_reply_rekomendasi(
    slots: Dict[str, Any],
    rekomendasi: List[Dict[str, Any]],
) -> str:
    if not rekomendasi:
        return "Maaf, saat ini belum ada buket yang tersedia di katalog."

    nama_produk = [p["name"] for p in rekomendasi]
    if len(nama_produk) == 1:
        daftar_nama = nama_produk[0]
    elif len(nama_produk) == 2:
        daftar_nama = f"{nama_produk[0]} dan {nama_produk[1]}"
    else:
        daftar_nama = f"{', '.join(nama_produk[:-1])}, dan {nama_produk[-1]}"

    konteks = []
    if slots.get("acara"):
        konteks.append(f"momen {slots['acara']}")
    if slots.get("warna"):
        konteks.append(f"nuansa {slots['warna']}")
    if slots.get("anggaran"):
        konteks.append(f"budget sekitar {_format_rp(slots['anggaran'])}")

    if len(konteks) == 1:
        prefix = f"Untuk {konteks[0]}, "
    elif len(konteks) > 1:
        prefix = f"Untuk {', '.join(konteks[:-1])}, dan {konteks[-1]}, "
    else:
        prefix = ""
    deskripsi_utama = rekomendasi[0].get("short_description", "").rstrip(".")
    detail_tambahan = f" — {deskripsi_utama}." if deskripsi_utama else "."
    return f"{prefix}saya merekomendasikan {daftar_nama}{detail_tambahan}"


def proses_chat(
    message: str,
    slots_lama: Optional[Dict[str, Any]] = None,
    nbq_model: Any = None,
    prompt_text: Optional[str] = None,
    catalog_products: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Menjalankan alur inferensi chat end-to-end sesuai kontrak API BloomCraft AI."""
    normalized_old = _normalize_session_slots(slots_lama)

    # 1. Pemahaman pesan dengan Gemini (pahami_pesan)
    if apakah_sapaan_saja(message):
        hasil_llm = {
            "intent": "sapaan",
            "acara": None,
            "anggaran": None,
            "warna": None,
            "jawaban": (
                "Halo! Selamat datang di Kembang Berseri. "
                "Buket bunganya ingin digunakan untuk acara apa kak?"
            ),
        }
    else:
        hasil_llm = pahami_pesan(
            message,
            normalized_old,
            prompt_text=prompt_text,
        )

    if hasil_llm.get("error"):
        logger.warning("LLM fallback aktif (%s), mempertahankan state lama.", hasil_llm["error"])

    # 2. Gabung state lama + hasil ekstraksi LLM baru
    slots_baru = _normalize_session_slots(gabung_state(normalized_old, hasil_llm))

    # 3. Prediksi NBQ + sinkronisasi override bila 3 slot sudah lengkap
    next_action, _confidence = tentukan_next_action(
        message,
        hasil_llm,
        slots_baru,
        nbq_model=nbq_model,
    )

    # 4. Pencocokan katalog produk (tiered matching & guaranteed fallback)
    rekomendasi: List[Dict[str, Any]] = []
    recommended_product_ids: List[str] = []

    if next_action == "tampilkan_rekomendasi":
        rekomendasi = recommend_products(slots_baru, products=catalog_products)
        # Validasi ulang keunikan ID terhadap katalog aktual
        seen = set()
        for produk in rekomendasi:
            pid = str(produk["id"])
            if pid not in seen and get_product_by_id(pid, products=catalog_products) is not None:
                seen.add(pid)
                recommended_product_ids.append(pid)

    base_product_id = recommended_product_ids[0] if recommended_product_ids else None
    product_name = rekomendasi[0]["name"] if rekomendasi else None

    # 5. Penyusunan replyText
    if next_action == "tampilkan_rekomendasi":
        reply_text = _susun_reply_rekomendasi(slots_baru, rekomendasi)
    else:
        llm_reply = str(hasil_llm.get("jawaban") or "").strip()
        reply_text = llm_reply if llm_reply else buat_jawaban_cadangan(next_action)

    # 6. Pembuatan CTA WhatsApp & 2D Canvas Builder
    customization_requested = apakah_minta_kustomisasi(message)
    explicit_admin_request = apakah_minta_admin(message)

    cta = build_cta(
        slots=slots_baru,
        next_action=next_action,
        base_product_id=base_product_id,
        product_name=product_name,
        customization_requested=customization_requested,
        explicit_admin_request=explicit_admin_request,
    )

    return {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "nextAction": next_action,
            "slots": slots_baru,
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(next_action),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta,
        },
    }


def proses_selection(
    field: str,
    value: Any,
    slots_lama: Optional[Dict[str, Any]] = None,
    nbq_model: Any = None,
    catalog_products: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Memperbarui satu slot langsung dari pilihan UI tanpa memanggil LLM."""
    if field not in ("acara", "anggaran", "warna"):
        raise ValueError("Field harus acara, anggaran, atau warna")

    slots = _normalize_session_slots(slots_lama)
    slots[field] = normalize_budget(value) if field == "anggaran" else str(value).strip().lower()

    teks_pilihan = {
        "acara": f"Saya memilih acara {slots['acara']}",
        "anggaran": f"Anggaran saya {slots['anggaran']}",
        "warna": f"Saya memilih warna {slots['warna']}",
    }[field]

    hasil_nbq = prediksi_nbq(
        teks_pilihan,
        acara_terisi=slots["acara"] is not None,
        anggaran_terisi=slots["anggaran"] is not None,
        warna_terisi=slots["warna"] is not None,
        model=nbq_model,
    )
    next_action = hasil_nbq["next_action"]

    if slot_lengkap(slots) and next_action in NBQ_SLOT_QUESTIONS:
        next_action = "tampilkan_rekomendasi"

    rekomendasi: List[Dict[str, Any]] = []
    recommended_product_ids: List[str] = []
    if next_action == "tampilkan_rekomendasi":
        rekomendasi = recommend_products(slots, products=catalog_products)
        recommended_product_ids = [str(p["id"]) for p in rekomendasi]

    base_product_id = recommended_product_ids[0] if recommended_product_ids else None
    product_name = rekomendasi[0]["name"] if rekomendasi else None

    reply_text = (
        _susun_reply_rekomendasi(slots, rekomendasi)
        if next_action == "tampilkan_rekomendasi"
        else buat_jawaban_cadangan(next_action)
    )

    cta = build_cta(
        slots=slots,
        next_action=next_action,
        base_product_id=base_product_id,
        product_name=product_name,
    )

    return {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "nextAction": next_action,
            "slots": slots,
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(next_action),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta,
        },
    }
