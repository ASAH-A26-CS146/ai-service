AE-2 FASTAPI – KEMBANG BERSERI

PERSYARATAN
- Python 3.13.4 (samakan dengan versi yang digunakan saat pengembangan)
- pip
- Gemini API Key

CARA MENJALANKAN

1. EXTRACT ZIP

Extract folder ai-service-main ke direktori yang diinginkan.

2. BUAT VIRTUAL ENVIRONMENT

python -m venv venv

3. AKTIFKAN VIRTUAL ENVIRONMENT

Windows:

venv\Scripts\activate

4. INSTALL DEPENDENCIES

pip install -r requirements.txt

5. KONFIGURASI API KEY

Salin file .env.example, kemudian ubah nama salinannya menjadi .env.

Isi API Key Gemini di dalam file .env:

GEMINI_API_KEY=API_KEY_MILIK_KAMU

6. JALANKAN FASTAPI

uvicorn main:app --reload

7. BUKA API DOCUMENTATION

Buka browser dan akses alamat berikut:

http://127.0.0.1:8000/docs

DAFTAR ENDPOINT

- GET /
- GET /health
- GET /dataset
- POST /chat
- POST /selection

CATATAN

- Pastikan virtual environment sudah aktif sebelum menjalankan perintah Uvicorn.
- Pastikan seluruh dependencies sudah berhasil di-install.
- Pastikan API Key Gemini valid dan koneksi internet tersedia.
- Jangan membagikan file .env yang berisi API Key pribadi.

Catatan sebelum deployment
Implementasi sekarang masih menggunakan penyimpanan in-memory (app.state.session_message_counts). Untuk deployment, perlu dipertimbangkan:
- Redis agar penghitung tidak hilang ketika server restart.
- Atomic counter agar aman ketika beberapa request masuk bersamaan.
- Masa kedaluwarsa sesi agar data penghitung tidak terus menumpuk.
Untuk saat ini, fitur 20 pesan per sesi sudah berhasil diuji pada lingkungan lokal.