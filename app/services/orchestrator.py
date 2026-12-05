"""Orkestrator utama inferensi BloomCraft AI (pahami_pesan -> gabung_state -> prediksi_nbq -> katalog & CTA)."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import app.ml.src.llm as llm
from app.core.config import settings
from app.ml.src.llm import gabung_state, pahami_pesan
from app.ml.src.predict import prediksi_nbq
from app.services.catalog_service import (
    get_product_by_id,
    normalize_budget,
    recommend_products,
)
from app.services.cta_builder import build_cta
from app.services.rate_limiter import check_and_increment_session_turn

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


def _pertanyaan_lanjutan_singkat(next_action: str) -> str:
    """Pertanyaan lanjutan ringkas tanpa salam/awalan dobel untuk disambung setelah jawaban LLM."""
    pertanyaan = {
        "tanya_acara": "Buket bunganya ingin digunakan untuk acara atau momen apa ya kak?",
        "tanya_anggaran": "Kisaran budget yang disiapkan sekitar berapa ya kak?",
        "tanya_warna": "Nuansa atau warna buket seperti apa yang diinginkan?",
    }
    return pertanyaan.get(next_action, "")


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


def _next_missing_slot_action(slots: Dict[str, Any]) -> Optional[str]:
    if slots.get("acara") is None:
        return "tanya_acara"
    if slots.get("anggaran") is None:
        return "tanya_anggaran"
    if slots.get("warna") is None:
        return "tanya_warna"
    return None


def _apakah_tanya_operasional(teks: str) -> bool:
    kata_kunci = (
        "ongkir",
        "pengiriman",
        "kirim",
        "alamat",
        "lokasi",
        "jam buka",
        "operasional",
        "bayar",
        "transfer",
        "cod",
        "pesan sekarang",
        "order",
        "berapa lama",
        "proses pembuatan",
        "pembuatannya",
        "kartu ucapan",
        "tahan berapa lama",
        "ready stock",
        "preorder",
        "pre-order",
        "same day",
        "sameday",
    )
    lowered = teks.lower()
    return any(kata in lowered for kata in kata_kunci)


def tentukan_next_action(
    teks: str,
    hasil_llm: Dict[str, Any],
    slots: Dict[str, Any],
    nbq_model: Any = None,
) -> Tuple[str, float]:
    """Menentukan nextAction menggunakan model NBQ dengan guard sapaan/di_luar_konteks dan slot override."""
    intent = str(hasil_llm.get("intent") or "").strip().lower()

    if intent == "sapaan":
        return "tanya_acara", 1.0

    if intent == "di_luar_konteks":
        return "di_luar_konteks", 1.0

    # Pertanyaan FAQ/operasional (proses pembuatan, kartu ucapan, ongkir, dll.)
    # selalu dijawab langsung oleh Gemini + tombol WhatsApp, tidak ditimpa rekomendasi ulang
    if (
        _apakah_tanya_operasional(teks)
        or apakah_minta_admin(teks)
        or intent in {"tanya_operasional", "tanya_info", "tanya_layanan", "arahkan_ke_whatsapp"}
    ):
        return "arahkan_ke_whatsapp", 1.0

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

    # Guard anti-false-positive arahkan_ke_whatsapp:
    # Jangan alihkan ke WhatsApp jika user tidak minta admin/operasional dan slot masih belum lengkap
    if (
        next_action == "arahkan_ke_whatsapp"
        and not slot_lengkap(slots)
        and not apakah_minta_admin(teks)
        and not _apakah_tanya_operasional(teks)
        and (intent == "pilih_buket" or confidence < 0.5)
    ):
        missing_action = _next_missing_slot_action(slots)
        if missing_action:
            next_action = missing_action

    # Pastikan tidak menanyakan ulang slot yang sudah terisi
    if next_action == "tanya_acara" and slots.get("acara") is not None:
        next_action = _next_missing_slot_action(slots) or "tampilkan_rekomendasi"
    elif next_action == "tanya_anggaran" and slots.get("anggaran") is not None:
        next_action = _next_missing_slot_action(slots) or "tampilkan_rekomendasi"
    elif next_action == "tanya_warna" and slots.get("warna") is not None:
        next_action = _next_missing_slot_action(slots) or "tampilkan_rekomendasi"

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
        return "Maaf kak, saat ini belum ada buket yang cocok di katalog. Boleh langsung chat admin via WhatsApp untuk request custom ya."

    nama_produk = [p["name"] for p in rekomendasi]
    if len(nama_produk) == 1:
        daftar_nama = nama_produk[0]
    elif len(nama_produk) == 2:
        daftar_nama = f"{nama_produk[0]} dan {nama_produk[1]}"
    else:
        daftar_nama = f"{', '.join(nama_produk[:-1])}, dan {nama_produk[-1]}"

    konteks = []
    if slots.get("acara"):
        konteks.append(f"acara {_format_label_acara(slots.get('acara'))}")
    if slots.get("warna"):
        warna_val = str(slots["warna"]).strip()
        if warna_val.lower() not in {"bebas", "apa saja", "terserah"}:
            konteks.append(f"nuansa {warna_val}")
    if slots.get("anggaran"):
        konteks.append(f"kisaran {_format_rp(slots['anggaran'])}")

    info_konteks = f" buat {' '.join(konteks)}" if konteks else ""

    if len(nama_produk) == 1:
        return (
            f"Ini pilihan buket yang pas{info_konteks}: {daftar_nama}. "
            "Silakan cek detailnya di bawah ya kak, kalau mau custom atau langsung pesan bisa klik tombolnya."
        )

    return (
        f"Ini beberapa pilihan buket yang cocok{info_konteks}: {daftar_nama}. "
        "Bisa langsung cek detailnya di bawah ya kak, kalau mau custom atau pesan tinggal klik tombolnya."
    )


def buat_respons_batas_giliran(slots: Dict[str, Any]) -> Dict[str, Any]:
    """Menyusun respons graceful 200 OK saat sesi mencapai MAX_CHAT_TURNS_PER_SESSION tanpa memanggil LLM."""
    max_turns = settings.MAX_CHAT_TURNS_PER_SESSION
    ringkasan = []
    if slots.get("acara"):
        ringkasan.append(f"acara {slots['acara']}")
    if slots.get("anggaran"):
        ringkasan.append(f"anggaran sekitar {_format_rp(slots['anggaran'])}")
    if slots.get("warna"):
        ringkasan.append(f"nuansa warna {slots['warna']}")

    has_any_slot = bool(ringkasan)
    if has_any_slot:
        info_slot = f" Preferensi yang sudah tercatat: {', '.join(ringkasan)}."
        ajakan = (
            " Silakan lanjutkan pemesanan atau konsultasi bersama admin kami melalui WhatsApp, "
            "atau langsung kustomisasi buketmu di 2D Bouquet Builder."
        )
    else:
        info_slot = ""
        ajakan = (
            " Silakan lanjutkan konsultasi atau pemesanan langsung bersama admin kami melalui WhatsApp."
        )

    reply_text = (
        f"Sesi konsultasi AI telah mencapai batas {max_turns} giliran percakapan."
        f"{info_slot}{ajakan}"
    )

    cta = build_cta(
        slots=slots,
        next_action="arahkan_ke_whatsapp",
        base_product_id=None,
        product_name=None,
        customization_requested=has_any_slot,
        explicit_admin_request=True,
    )

    return {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "replyText": reply_text,
            "suggestedFollowUps": [],
            "recommendedProductIds": [],
            "cta": cta,
            "nextAction": "arahkan_ke_whatsapp",
            "slots": slots,
        },
    }


def proses_chat(
    message: str,
    slots_lama: Optional[Dict[str, Any]] = None,
    nbq_model: Any = None,
    prompt_text: Optional[str] = None,
    catalog_products: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    turn_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Menjalankan alur inferensi chat end-to-end sesuai kontrak API BloomCraft AI."""
    normalized_old = _normalize_session_slots(slots_lama)

    # 0. Pemeriksaan batas giliran percakapan per sesi (tanpa memanggil LLM bila tercapai)
    allowed, _current_turn = check_and_increment_session_turn(
        session_id=session_id,
        client_turn_count=turn_count,
    )
    if not allowed:
        logger.info(
            "Batas giliran percakapan tercapai (session_id=%s, max=%d)",
            session_id or "-",
            settings.MAX_CHAT_TURNS_PER_SESSION,
        )
        return buat_respons_batas_giliran(normalized_old)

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
    llm_reply = str(hasil_llm.get("jawaban") or "").strip()
    slots_unchanged_and_complete = slot_lengkap(normalized_old) and slots_baru == normalized_old

    if next_action == "tampilkan_rekomendasi":
        # Jika 3 slot sudah lengkap sebelumnya dan user mengajukan pertanyaan baru (tanpa ubah slot),
        # utamakan jawaban asli Gemini agar tidak mengulang kalimat rekomendasi yang sama
        if slots_unchanged_and_complete and "?" in message and llm_reply:
            reply_text = llm_reply
        else:
            reply_text = _susun_reply_rekomendasi(slots_baru, rekomendasi)
    else:
        if llm_reply:
            if next_action in NBQ_SLOT_QUESTIONS and "?" not in llm_reply:
                follow_up_q = _pertanyaan_lanjutan_singkat(next_action)
                reply_text = f"{llm_reply} {follow_up_q}".strip()
            else:
                reply_text = llm_reply
        else:
            reply_text = buat_jawaban_cadangan(next_action)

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

    # Catatan desain kompatibilitas:
    # `nextAction` dan `slots` tetap disertakan bersama field inti UI (`replyText`,
    # `suggestedFollowUps`, `recommendedProductIds`, `cta`) agar klien stateless
    # dapat mempertahankan state multi-giliran dan tetap kompatibel dengan Postman TC-01..TC-11.
    return {
        "success": True,
        "message": "Respons AI berhasil dibuat",
        "data": {
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(next_action),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta,
            "nextAction": next_action,
            "slots": slots_baru,
        },
    }


def _format_label_acara(acara: Optional[str]) -> str:
    if not acara:
        return ""
    mapping = {
        "wisuda": "wisuda",
        "ulang_tahun": "ulang tahun",
        "anniversary": "anniversary",
        "valentine": "Valentine",
        "hari_ibu": "Hari Ibu",
        "selamat": "ucapan selamat",
        "just_because_flowers": "kejutan spesial",
        "umum": "momen spesial",
    }
    key = str(acara).strip().lower()
    return mapping.get(key, key.replace("_", " "))


def _susun_reply_selection(
    field: str,
    slots: Dict[str, Any],
    next_action: str,
) -> str:
    """Menyusun balasan konfirmasi + pertanyaan follow-up kontekstual untuk /api/v1/selection."""
    acara_label = _format_label_acara(slots.get("acara"))
    anggaran = slots.get("anggaran")
    anggaran_label = f"Rp {int(anggaran):,}".replace(",", ".") if anggaran else ""
    warna = str(slots.get("warna") or "").strip()

    if field == "acara" and acara_label:
        pembuka = f"Siap kak, untuk momen {acara_label} ya!"
    elif field == "anggaran" and anggaran_label:
        konteks_acara = f" untuk acara {acara_label}" if acara_label else ""
        pembuka = f"Oke, budget sekitar {anggaran_label}{konteks_acara} sudah kami catat!"
    elif field == "warna" and warna:
        pembuka = f"Pilihan nuansa warna {warna} cantik banget kak!"
    else:
        pembuka = "Pilihan kamu sudah kami catat ya kak!"

    pertanyaan_lanjut = {
        "tanya_acara": "Buket bunganya nanti ingin diberikan untuk acara atau momen apa?",
        "tanya_anggaran": "Biar rekomendasinya makin pas, kisaran budget yang disiapkan sekitar berapa?",
        "tanya_warna": "Nuansa atau warna buket seperti apa yang paling disukai (misalnya pastel, cerah, merah, atau bebas)?",
    }

    if next_action in pertanyaan_lanjut:
        return f"{pembuka} {pertanyaan_lanjut[next_action]}"

    return buat_jawaban_cadangan(next_action)


def proses_selection(
    field: str,
    value: Any,
    slots_lama: Optional[Dict[str, Any]] = None,
    nbq_model: Any = None,
    prompt_text: Optional[str] = None,
    catalog_products: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Memperbarui satu slot dari pilihan UI lalu menyusun respons natural melalui LLM (dengan fallback aman)."""
    if field not in ("acara", "anggaran", "warna"):
        raise ValueError("Field harus acara, anggaran, atau warna")

    slots = _normalize_session_slots(slots_lama)
    slots[field] = normalize_budget(value) if field == "anggaran" else str(value).strip().lower()

    acara_label = _format_label_acara(slots.get("acara"))
    anggaran_label = _format_rp(slots.get("anggaran"))
    teks_pilihan = {
        "acara": f"Saya memilih buket untuk acara {acara_label}",
        "anggaran": f"Anggaran saya sekitar {anggaran_label}",
        "warna": f"Saya memilih nuansa warna {slots['warna']}",
    }[field]

    # Panggil LLM agar balasan tetap natural & kontekstual; fallback aman jika LLM gagal
    hasil_llm: Dict[str, Any] = {"intent": "pilih_buket", "jawaban": ""}
    try:
        hasil_llm = pahami_pesan(
            teks_pilihan,
            slots,
            prompt_text=prompt_text,
        )
    except Exception as exc:
        logger.warning("LLM fallback aktif pada /selection (%s)", type(exc).__name__)

    next_action, _confidence = tentukan_next_action(
        teks_pilihan,
        {"intent": "pilih_buket"},
        slots,
        nbq_model=nbq_model,
    )

    rekomendasi: List[Dict[str, Any]] = []
    recommended_product_ids: List[str] = []
    if next_action == "tampilkan_rekomendasi":
        rekomendasi = recommend_products(slots, products=catalog_products)
        seen = set()
        for produk in rekomendasi:
            pid = str(produk["id"])
            if pid not in seen and get_product_by_id(pid, products=catalog_products) is not None:
                seen.add(pid)
                recommended_product_ids.append(pid)

    base_product_id = recommended_product_ids[0] if recommended_product_ids else None
    product_name = rekomendasi[0]["name"] if rekomendasi else None

    if next_action == "tampilkan_rekomendasi":
        reply_text = _susun_reply_rekomendasi(slots, rekomendasi)
    else:
        llm_reply = (
            ""
            if hasil_llm.get("error")
            else str(hasil_llm.get("jawaban") or "").strip()
        )
        if llm_reply:
            if next_action in NBQ_SLOT_QUESTIONS and "?" not in llm_reply:
                follow_up_q = _pertanyaan_lanjutan_singkat(next_action)
                reply_text = f"{llm_reply} {follow_up_q}".strip()
            else:
                reply_text = llm_reply
        else:
            reply_text = _susun_reply_selection(field, slots, next_action)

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
            "replyText": reply_text,
            "suggestedFollowUps": buat_suggested_followups(next_action),
            "recommendedProductIds": recommended_product_ids,
            "cta": cta,
            "nextAction": next_action,
            "slots": slots,
        },
    }
