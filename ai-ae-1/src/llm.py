import json
import os
import re
import time

# ---- Pengaturan (ubah di sini kalau perlu) ----
NAMA_MODEL = 'gemini-3.5-flash-lite'   # samakan dengan nama model yang berhasil di notebook
SUHU = 0.1                         # rendah = jawaban stabil, tidak "kreatif"
JEDA_DETIK = 5                     # jeda setelah tiap panggilan (menghindari batas gratis)
PERCOBAAN = 2                      # berapa kali mencoba lagi bila gagal

ACARA_RESMI = ['anniversary', 'ulang tahun', 'wisuda',
               'just because flowers', 'hari ibu', 'valentine']
INTENT_VALID = ['sapaan', 'pilih_buket', 'operasional', 'di_luar_konteks']

# Penyelamat kecil kalau LLM menulis sinonim alih-alih acara resmi
SINONIM_ACARA = {'kelulusan': 'wisuda', 'lulus': 'wisuda', 'graduation': 'wisuda',
                 'ultah': 'ulang tahun', 'birthday': 'ulang tahun',
                 'just because': 'just because flowers', 'tanpa alasan': 'just because flowers'}

FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
PROMPT_FINAL = os.path.join(FOLDER_INI, '..', 'prompts', 'prompt_final.txt')

_client = None


def _ambil_client():
    # Membuat koneksi ke Gemini sekali saja, memakai key dari environment variable.
    global _client
    if _client is None:
        from google import genai
        kunci = os.environ.get('GEMINI_API_KEY')
        if not kunci:
            raise RuntimeError('GEMINI_API_KEY belum diisi')
        _client = genai.Client(api_key=kunci)
    return _client


def panggil_llm(prompt_sistem, teks, state):
    # Satu kali panggilan ke Gemini. Mengembalikan teks mentah (diharapkan berisi JSON).
    from google.genai import types
    isi = ('Data yang sudah diketahui: ' + json.dumps(state, ensure_ascii=False) + '\n'
           'PESAN TERBARU: ' + teks)
    balasan = _ambil_client().models.generate_content(
        model=NAMA_MODEL,
        contents=isi,
        config=types.GenerateContentConfig(
            system_instruction=prompt_sistem,
            temperature=SUHU,
            response_mime_type='application/json',   # meminta balasan berbentuk JSON
        ),
    )
    return balasan.text


def bersihkan_json(teks_mentah):
    # Mengubah teks balasan menjadi dict. Menangani balasan yang dibungkus ```json ... ```.
    teks = (teks_mentah or '').strip()
    teks = re.sub(r'^```(?:json)?|```$', '', teks, flags=re.MULTILINE).strip()
    try:
        return json.loads(teks)
    except json.JSONDecodeError:
        cocok = re.search(r'\{.*\}', teks, flags=re.DOTALL)   # ambil bagian {...} saja
        if cocok:
            return json.loads(cocok.group(0))
        raise


def validasi(data):
    # Memastikan isi JSON sesuai aturan. Nilai yang tidak sah diganti kosong (None).
    intent = str(data.get('intent', '')).strip().lower()
    if intent not in INTENT_VALID:
        intent = 'tidak_jelas'

    acara = data.get('acara')
    acara = str(acara).strip().lower() if acara else None
    acara = SINONIM_ACARA.get(acara, acara)
    if acara not in ACARA_RESMI:
        acara = None

    anggaran = data.get('anggaran')
    try:
        if isinstance(anggaran, bool):
            raise ValueError
        if isinstance(anggaran, str):
            s = anggaran.strip()
            if s.startswith('-'):
                raise ValueError                          # negatif ditolak
            s = re.sub(r'[.,]\d{1,2}$', '', s)            # buang desimal: 150000,50 atau 150000.5
            anggaran = re.sub(r'\D', '', s)               # buang titik ribuan, 'Rp', dll.
        anggaran = int(anggaran)
        if anggaran < 1000:                               # nol, negatif, atau terlalu kecil
            anggaran = None
    except (TypeError, ValueError):
        anggaran = None

    warna = data.get('warna')
    warna = str(warna).strip().lower() if warna else None
    warna = warna or None

    jawaban = str(data.get('jawaban') or '').strip()
    return {'intent': intent, 'acara': acara, 'anggaran': anggaran,
            'warna': warna, 'jawaban': jawaban}


def hasil_aman(pesan_error=''):
    # Hasil cadangan bila LLM gagal. Semua kosong, aplikasi tetap bisa jalan.
    return {'intent': 'tidak_jelas', 'acara': None, 'anggaran': None,
            'warna': None, 'jawaban': '', 'error': pesan_error}


def pahami_pesan(teks, state=None, prompt_path=None):
    # FUNGSI UTAMA. Dipanggil oleh FastAPI untuk setiap pesan teks pelanggan.
    # teks  : pesan terbaru pelanggan
    # state : {'acara':..., 'anggaran':..., 'warna':...} dari percakapan sebelumnya
    # hasil : {'intent','acara','anggaran','warna','jawaban'} (+ 'error' bila gagal)
    state = state or {'acara': None, 'anggaran': None, 'warna': None}
    with open(prompt_path or PROMPT_FINAL, encoding='utf-8') as f:
        prompt_sistem = f.read()

    kesalahan = ''
    for percobaan in range(PERCOBAAN + 1):
        try:
            mentah = panggil_llm(prompt_sistem, teks, state)
            hasil = validasi(bersihkan_json(mentah))
            time.sleep(JEDA_DETIK)
            return hasil
        except Exception as e:
            kesalahan = type(e).__name__ + ': ' + str(e)[:200]
            time.sleep(JEDA_DETIK * (percobaan + 1) * 2)      # tunggu lebih lama tiap gagal
    return hasil_aman(kesalahan)


def gabung_state(state_lama, hasil):
    # Menggabungkan state lama dengan hasil pesan baru. Nilai baru menang, kosong tidak menimpa.
    baru = dict(state_lama or {'acara': None, 'anggaran': None, 'warna': None})
    for kunci in ['acara', 'anggaran', 'warna']:
        if hasil.get(kunci) is not None:
            baru[kunci] = hasil[kunci]
    return baru
