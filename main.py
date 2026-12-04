
# ==========================================
# FASTAPI - AE-2
# Integrasi NBQ + Gemini LLM
# ==========================================

import sys
import logging
import pandas as pd

from pathlib import Path
from typing import Optional, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# ==========================================
# 1. KONFIGURASI PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
AE1_DIR = BASE_DIR / "ai-ae-1"

load_dotenv(BASE_DIR / ".env")

# Menghubungkan Python dengan source code AE-1
sys.path.insert(0, str(AE1_DIR))


# ==========================================
# 2. IMPORT MODUL AE-1
# ==========================================

import src.llm as llm
from src.llm import pahami_pesan, gabung_state
from src.predict import prediksi_nbq

# Menghilangkan jeda 5 detik pada LLM
llm.JEDA_DETIK = 0


# ==========================================
# 3. KONFIGURASI FASTAPI
# ==========================================

app = FastAPI(
    title="AI Bouquet Recommendation API",
    description="API integrasi NBQ dan Gemini LLM untuk chatbot buket bunga",
    version="1.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# 4. DATASET DUMMY REKOMENDASI BUKET
# ==========================================

DATASET_PATH = BASE_DIR / "data" / "dataset_buket.csv"

df_buket = pd.read_csv(DATASET_PATH)

logger.info(
    "Dataset buket berhasil dimuat: %s produk",
    len(df_buket)
)

# ==========================================
# 4. DATA STATE
# ==========================================

class StateData(BaseModel):
    acara: Optional[str] = None
    anggaran: Optional[int] = None
    warna: Optional[str] = None


class ChatRequest(BaseModel):
    teks: str = Field(min_length=1)
    state: StateData = Field(default_factory=StateData)


class SelectionRequest(BaseModel):
    field: str
    value: Any
    state: StateData = Field(default_factory=StateData)


# ==========================================
# 5. KALIMAT CADANGAN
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
            "Terima kasih! Berikutnya kamu bisa melihat rekomendasi buket yang tersedia.",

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
# 6. FUNGSI REKOMENDASI BUKET
# ==========================================

def cari_rekomendasi(state):

    acara = state.get("acara")
    anggaran = state.get("anggaran")
    warna = state.get("warna")

    # Memastikan semua preferensi sudah tersedia
    if not acara or not anggaran or not warna:
        return []

    # Filter produk berdasarkan preferensi pengguna
    hasil = df_buket[
        (df_buket["acara"].str.lower() == acara.lower()) &
        (df_buket["warna"].str.lower() == warna.lower()) &
        (df_buket["harga"] <= anggaran) &
        (df_buket["stok"] > 0)
    ]

    # Mengurutkan produk berdasarkan harga
    hasil = hasil.sort_values(by="harga")

    return hasil.to_dict(orient="records")


def tambahkan_rekomendasi(response, state):

    if response["next_action"] == "tampilkan_rekomendasi":

        hasil = cari_rekomendasi(state)

        response["rekomendasi"] = {
            "total": len(hasil),
            "produk": hasil
        }

        if hasil:
            response["jawaban"] = (
                f"Saya menemukan {len(hasil)} buket "
                "yang sesuai dengan preferensi kamu."
            )
        else:
            response["jawaban"] = (
                "Maaf, belum ada buket yang sesuai dengan "
                "kombinasi acara, anggaran, dan warna tersebut."
            )

    return response

# ==========================================
# 7. PROSES PESAN PELANGGAN
# ==========================================

def proses_pesan(teks, state):

    # Langkah 1: LLM memahami pesan pelanggan
    hasil = pahami_pesan(teks, state)

    # Langkah 2: Menggabungkan state lama dan data baru
    state_baru = gabung_state(state, hasil)

    # Langkah 3: NBQ menentukan langkah berikutnya
    if hasil["intent"] == "sapaan":

        next_action = "tanya_acara"
        confidence = 1.0

    else:

        nbq = prediksi_nbq(
            teks,
            acara_terisi=state_baru["acara"] is not None,
            anggaran_terisi=state_baru["anggaran"] is not None,
            warna_terisi=state_baru["warna"] is not None
        )

        next_action = nbq["next_action"]
        confidence = nbq["confidence"]

    # Langkah 4: Menentukan jawaban chatbot
    jawaban = hasil.get("jawaban", "").strip()

    # Jika LLM gagal atau tidak memberikan jawaban,
    # gunakan kalimat cadangan berdasarkan next_action.
    if not jawaban:
        jawaban = buat_jawaban_cadangan(next_action)

    # Log jika Gemini mengalami kegagalan
    if hasil.get("error"):
        logger.warning("LLM fallback: %s", hasil["error"])

    response = {
        "status": "success",
        "intent": hasil["intent"],
        "next_action": next_action,
        "confidence": confidence,
        "state": state_baru,
        "jawaban": jawaban
    }

    # Menambahkan rekomendasi jika preferensi sudah lengkap
    response = tambahkan_rekomendasi(response, state_baru)

    return response

# ==========================================
# 8. ENDPOINT UTAMA
# ==========================================

@app.get("/")
def home():
    return {
        "status": "online",
        "message": "AI Bouquet Recommendation API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "nbq": "loaded"
    }

@app.get("/dataset")
def lihat_dataset():

    return {
        "status": "success",
        "total_produk": len(df_buket),
        "produk": df_buket.to_dict(orient="records")
    }

@app.post("/chat")
def chat(request: ChatRequest):

    teks = request.teks.strip()

    if not teks:
        raise HTTPException(
            status_code=400,
            detail="Pesan tidak boleh kosong"
        )

    state = request.state.model_dump()

    try:
        hasil = proses_pesan(teks, state)
        return hasil

    except Exception as e:
        logger.exception("Terjadi kesalahan saat memproses chat")

        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada pemrosesan pesan"
        )


# ==========================================
# 9. ENDPOINT PILIHAN POP-UP
# ==========================================

@app.post("/selection")
def selection(request: SelectionRequest):

    state = request.state.model_dump()

    field = request.field
    value = request.value

    # Memastikan field yang dipilih valid
    if field not in ["acara", "anggaran", "warna"]:
        raise HTTPException(
            status_code=400,
            detail="Field harus acara, anggaran, atau warna"
        )

    # Validasi pilihan acara
    if field == "acara":
        if not isinstance(value, str) or value.lower() not in llm.ACARA_RESMI:
            raise HTTPException(
                status_code=400,
                detail="Pilihan acara tidak valid"
            )
        value = value.lower()

    # Validasi anggaran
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
                detail="Anggaran harus berupa angka minimal 1000"
            )

    # Validasi warna
    elif field == "warna":
        if not isinstance(value, str) or not value.strip():
            raise HTTPException(
                status_code=400,
                detail="Warna tidak boleh kosong"
            )
        value = value.strip().lower()

    # Langsung memperbarui state tanpa memanggil Gemini
    state[field] = value

    # Teks representasi pilihan untuk NBQ
    teks_pilihan = {
        "acara": f"Saya memilih acara {value}",
        "anggaran": f"Anggaran saya {value}",
        "warna": f"Saya memilih warna {value}"
    }[field]

    # NBQ menentukan langkah selanjutnya
    nbq = prediksi_nbq(
        teks_pilihan,
        acara_terisi=state["acara"] is not None,
        anggaran_terisi=state["anggaran"] is not None,
        warna_terisi=state["warna"] is not None
    )

    next_action = nbq["next_action"]

    response = {
        "status": "success",
        "intent": "pilih_buket",
        "next_action": next_action,
        "confidence": nbq["confidence"],
        "state": state,
        "jawaban": buat_jawaban_cadangan(next_action)
    }

    response = tambahkan_rekomendasi(response, state)

    return response
