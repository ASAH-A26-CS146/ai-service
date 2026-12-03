import json
import os
import re
import time

# ---- Pengaturan (terpusat dari environment variable / .env) ----
NAMA_MODEL = os.environ.get("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite")
SUHU = float(os.environ.get("GEMINI_TEMPERATURE", "0.1"))
JEDA_DETIK = 5
PERCOBAAN = 2
TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "15000"))

ACARA_RESMI = [
    "anniversary",
    "ulang tahun",
    "wisuda",
    "just because flowers",
    "hari ibu",
    "valentine",
]
INTENT_VALID = ["sapaan", "pilih_buket", "operasional", "di_luar_konteks"]

# Penyelamat kecil kalau LLM menulis sinonim alih-alih acara resmi
SINONIM_ACARA = {
    "kelulusan": "wisuda",
    "lulus": "wisuda",
    "graduation": "wisuda",
    "wisda": "wisuda",
    "ultah": "ulang tahun",
    "birthday": "ulang tahun",
    "bday": "ulang tahun",
    "anniv": "anniversary",
    "aniv": "anniversary",
    "just because": "just because flowers",
    "tanpa alasan": "just because flowers",
}

FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
PROMPT_FINAL = os.path.join(FOLDER_INI, "..", "prompts", "prompt_final.txt")

_client = None
_prompt_cache = {}


def _ambil_client():
    """Membuat koneksi ke Gemini sekali saja, memakai key dari environment variable."""
    global _client
    if _client is None:
        from google import genai
        from google.genai import types

        kunci = os.environ.get("GEMINI_API_KEY")
        if not kunci:
            raise RuntimeError("GEMINI_API_KEY belum diisi")
        _client = genai.Client(
            api_key=kunci,
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
    return _client


def load_prompt(prompt_path=None, force_reload=False):
    """Memuat dan meng-cache isi system prompt agar tidak membaca disk di tiap request."""
    resolved = str(prompt_path or os.environ.get("LLM_PROMPT_PATH") or PROMPT_FINAL)
    if force_reload or resolved not in _prompt_cache:
        with open(resolved, encoding="utf-8") as f:
            _prompt_cache[resolved] = f.read()
    return _prompt_cache[resolved]


def panggil_llm(prompt_sistem, teks, state):
    """Satu kali panggilan ke Gemini. Mengembalikan teks mentah (diharapkan berisi JSON)."""
    from google.genai import types

    model_name = os.environ.get("GEMINI_MODEL_NAME", NAMA_MODEL)
    temperature = float(os.environ.get("GEMINI_TEMPERATURE", str(SUHU)))
    isi = (
        "Data yang sudah diketahui: "
        + json.dumps(state, ensure_ascii=False)
        + "\nPESAN TERBARU: "
        + teks
    )
    balasan = _ambil_client().models.generate_content(
        model=model_name,
        contents=isi,
        config=types.GenerateContentConfig(
            system_instruction=prompt_sistem,
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    return balasan.text


def bersihkan_json(teks_mentah):
    """Mengubah teks balasan menjadi dict. Menangani balasan yang dibungkus ```json ... ```."""
    teks = (teks_mentah or "").strip()
    teks = re.sub(r"^```(?:json)?|```$", "", teks, flags=re.MULTILINE).strip()
    try:
        return json.loads(teks)
    except json.JSONDecodeError:
        cocok = re.search(r"\{.*\}", teks, flags=re.DOTALL)
        if cocok:
            return json.loads(cocok.group(0))
        raise


def validasi(data):
    """Memastikan isi JSON sesuai aturan. Nilai yang tidak sah diganti kosong (None)."""
    intent = str(data.get("intent", "")).strip().lower()
    if intent not in INTENT_VALID:
        intent = "tidak_jelas"

    acara = data.get("acara")
    acara = str(acara).strip().lower() if acara else None
    acara = SINONIM_ACARA.get(acara, acara)
    if acara not in ACARA_RESMI:
        acara = None

    anggaran = data.get("anggaran")
    try:
        if isinstance(anggaran, str):
            anggaran = re.sub(r"\D", "", anggaran)
        anggaran = int(anggaran)
        if anggaran < 1000:
            anggaran = None
    except (TypeError, ValueError):
        anggaran = None

    warna = data.get("warna")
    warna = str(warna).strip().lower() if warna else None
    warna = warna or None

    jawaban = str(data.get("jawaban") or "").strip()
    return {
        "intent": intent,
        "acara": acara,
        "anggaran": anggaran,
        "warna": warna,
        "jawaban": jawaban,
    }


def hasil_aman(pesan_error=""):
    """Hasil cadangan bila LLM gagal. Semua kosong, aplikasi tetap bisa jalan."""
    return {
        "intent": "tidak_jelas",
        "acara": None,
        "anggaran": None,
        "warna": None,
        "jawaban": "",
        "error": pesan_error,
    }


def pahami_pesan(teks, state=None, prompt_path=None, prompt_text=None):
    """FUNGSI UTAMA. Dipanggil oleh FastAPI untuk setiap pesan teks pelanggan."""
    state = state or {"acara": None, "anggaran": None, "warna": None}
    prompt_sistem = prompt_text if prompt_text is not None else load_prompt(prompt_path)

    kesalahan = ""
    for percobaan in range(PERCOBAAN + 1):
        try:
            mentah = panggil_llm(prompt_sistem, teks, state)
            hasil = validasi(bersihkan_json(mentah))
            if JEDA_DETIK > 0:
                time.sleep(JEDA_DETIK)
            return hasil
        except Exception as e:
            kesalahan = type(e).__name__ + ": " + str(e)[:200]
            if percobaan < PERCOBAAN:
                delay = (JEDA_DETIK * (percobaan + 1) * 2) if JEDA_DETIK > 0 else (0.5 * (percobaan + 1))
                time.sleep(delay)
    return hasil_aman(kesalahan)


def gabung_state(state_lama, hasil):
    """Menggabungkan state lama dengan hasil pesan baru. Nilai baru menang, kosong tidak menimpa."""
    baru = dict(state_lama or {"acara": None, "anggaran": None, "warna": None})
    for kunci in ["acara", "anggaran", "warna"]:
        if hasil.get(kunci) is not None:
            baru[kunci] = hasil[kunci]
    return baru
