# BloomCraft AI – FastAPI Backend

BloomCraft AI merupakan layanan backend berbasis **FastAPI** untuk chatbot rekomendasi buket bunga pada UMKM florist **Kembang Berseri**.

Sistem ini mengintegrasikan model **Next-Best-Question (NBQ)** berbasis TF-IDF dan Logistic Regression dengan **Google Gemini API** untuk memahami pesan pelanggan. Backend juga mengelola state percakapan, katalog produk, serta menghasilkan rekomendasi buket berdasarkan kebutuhan pelanggan.

## Daftar Isi

- [Deskripsi Proyek](#deskripsi-proyek)
- [Fitur Utama](#fitur-utama)
- [Tech Stack](#tech-stack)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Struktur Folder](#struktur-folder)
- [Alur Kerja Sistem](#alur-kerja-sistem)
- [Model AI](#model-ai)
- [Konfigurasi Environment](#konfigurasi-environment)
- [Setup dan Cara Menjalankan](#setup-dan-cara-menjalankan)
- [API Documentation](#api-documentation)
- [Pengujian API](#pengujian-api)
- [Tim Pengembang](#tim-pengembang)

---

## Deskripsi Proyek

BloomCraft AI dikembangkan untuk membantu pelanggan Kembang Berseri dalam menemukan buket bunga yang sesuai dengan kebutuhan dan preferensi mereka.

Chatbot menggunakan pendekatan percakapan bertahap dengan mengumpulkan tiga informasi utama:

1. **Acara:** tujuan pembelian buket, seperti wisuda, ulang tahun, atau anniversary.
2. **Anggaran:** budget yang disediakan pelanggan.
3. **Warna:** preferensi warna buket.

Setelah informasi terkumpul, sistem akan memberikan rekomendasi produk yang sesuai dengan preferensi pelanggan.

## Fitur Utama

- **Pemahaman Pesan:** Menggunakan Gemini API untuk memahami pesan pelanggan dan mengekstrak informasi yang relevan.
- **Prediksi Next-Best-Question:** Menggunakan model NBQ untuk menentukan tindakan atau pertanyaan selanjutnya.
- **State Management:** Mengelola informasi acara, anggaran, dan warna selama percakapan berlangsung.
- **Rekomendasi Produk:** Menampilkan produk berdasarkan preferensi pelanggan dan data katalog.
- **Respons Chatbot:** Menghasilkan respons percakapan berdasarkan hasil pemrosesan AI.
- **API Backend:** Menyediakan endpoint untuk komunikasi antara chatbot dan aplikasi frontend.

## Tech Stack

| Komponen | Teknologi |
|---|---|
| Bahasa Pemrograman | Python 3.13.4 |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Machine Learning | Scikit-learn |
| Model NBQ | TF-IDF + Logistic Regression |
| Large Language Model | Google Gemini |
| AI Integration | Google GenAI SDK |
| Data Processing | NumPy, SciPy |
| Model Serialization | Joblib |
| Environment Configuration | Python-dotenv |
| API Testing | Swagger UI, Postman |

## Arsitektur Sistem

Sistem terdiri dari dua bagian utama:

**1. AE-1 – AI Model**

Bertanggung jawab terhadap pengembangan model NBQ dan pemahaman pesan menggunakan Gemini. Komponen ini menyediakan model, preprocessing, serta prompt yang digunakan dalam proses prediksi.

**2. AE-2 – FastAPI Backend**

Bertanggung jawab terhadap integrasi model AI dengan backend, pengelolaan state percakapan, pemrosesan katalog produk, serta penyediaan endpoint API.

Kedua bagian tersebut diintegrasikan agar proses pemahaman pesan, prediksi tindakan berikutnya, dan rekomendasi produk dapat berjalan dalam satu layanan backend.

## Struktur Folder

```text
fastapi-ai/
│
├── ai-ae-1/
│   ├── data/
│   ├── hasil/
│   ├── models/
│   ├── notebooks/
│   ├── prompts/
│   ├── src/
│   └── requirements.txt
│
├── app/
│   ├── api/
│   │   └── v1/
│   │       └── chat.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── logging_config.py
│   │
│   ├── ml/
│   │   ├── models/
│   │   ├── prompts/
│   │   └── src/
│   │       ├── evaluate.py
│   │       ├── llm.py
│   │       ├── predict.py
│   │       └── preprocess.py
│   │
│   ├── schemas/
│   │   └── chat.py
│   │
│   ├── services/
│   │   ├── catalog_service.py
│   │   ├── cta_builder.py
│   │   └── orchestrator.py
│   │
│   └── main.py
│
├── data/
│   ├── data_tambahan_ae1.csv
│   ├── dataset_nbq.csv
│   ├── dummy_dataset_buket.csv
│   ├── dummy_products.json
│   ├── test.csv
│   ├── train.csv
│   └── val.csv
│
├── postman/
│   ├── BloomCraft_AI.postman_collection.json
│   └── BloomCraft_AI.postman_environment.json
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Penjelasan Folder

| Folder/File | Fungsi |
|---|---|
| `ai-ae-1/` | Menyimpan aset dan dokumentasi pengembangan model AI AE-1. |
| `app/api/` | Menyimpan endpoint API. |
| `app/core/` | Mengatur konfigurasi aplikasi dan logging. |
| `app/ml/` | Menyimpan model, prompt, dan modul pemrosesan AI yang digunakan backend. |
| `app/schemas/` | Mendefinisikan struktur data request dan response API. |
| `app/services/` | Mengelola layanan katalog, CTA, dan orkestrasi chatbot. |
| `app/main.py` | Entry point aplikasi FastAPI. |
| `data/` | Menyimpan dataset dan data katalog produk. |
| `postman/` | Menyimpan collection dan environment untuk pengujian API. |
| `.env.example` | Template konfigurasi environment. |
| `requirements.txt` | Daftar dependencies untuk menjalankan backend. |

## Alur Kerja Sistem

Secara umum, proses chatbot berlangsung melalui tahapan berikut:

1. Pelanggan mengirimkan pesan melalui aplikasi.
2. Backend menerima pesan melalui endpoint chat.
3. Gemini memahami pesan dan mengekstrak informasi seperti intent, acara, anggaran, warna, dan jawaban.
4. Backend menggabungkan informasi baru dengan state percakapan sebelumnya.
5. Model NBQ menentukan `next_action` berdasarkan pesan dan informasi yang telah terkumpul.
6. Backend memproses tindakan berdasarkan hasil prediksi.
7. Jika informasi sudah lengkap, sistem mengambil produk yang sesuai dari katalog.
8. Backend mengembalikan respons kepada frontend dalam format JSON.

## Model AI

### 1. Next-Best-Question (NBQ)

Model NBQ digunakan untuk menentukan langkah selanjutnya dalam percakapan chatbot.

Model menggunakan pendekatan:

- TF-IDF sebagai ekstraksi fitur teks.
- Logistic Regression sebagai algoritma klasifikasi.
- Joblib untuk menyimpan dan memuat model.

Enam label prediksi NBQ:

| Label | Keterangan |
|---|---|
| `tanya_acara` | Menanyakan acara pelanggan. |
| `tanya_anggaran` | Menanyakan anggaran pelanggan. |
| `tanya_warna` | Menanyakan warna buket. |
| `tampilkan_rekomendasi` | Menampilkan rekomendasi produk. |
| `arahkan_ke_whatsapp` | Mengarahkan pelanggan ke WhatsApp admin. |
| `di_luar_konteks` | Menangani pesan di luar konteks toko. |

File model utama:

```text
ai-ae-1/models/nbq_tfidf_lr.joblib
```

### 2. Large Language Model (LLM)

Sistem menggunakan Google Gemini API untuk memahami pesan pelanggan.

LLM bertugas mengekstrak informasi dari pesan pelanggan, antara lain:

- `intent`
- `acara`
- `anggaran`
- `warna`
- `jawaban`

Hasil pemahaman pesan kemudian diproses oleh backend sebelum digunakan oleh model NBQ.

LLM berperan dalam memahami pesan, sedangkan keputusan `next_action` ditentukan oleh model NBQ dan aturan sistem.

File prompt utama:

```text
ai-ae-1/prompts/prompt_final.txt
```

## Konfigurasi Environment

Aplikasi membutuhkan konfigurasi environment agar dapat mengakses layanan Gemini dan menentukan lokasi file yang digunakan.

Salin file `.env.example` menjadi `.env`, kemudian sesuaikan nilainya.

Contoh konfigurasi:

```env
GEMINI_API_KEY=ISI_DENGAN_GEMINI_API_KEY_ANDA

GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TEMPERATURE=0.1

APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO

NBQ_MODEL_PATH=ai-ae-1/models/nbq_tfidf_lr.joblib
LLM_PROMPT_PATH=ai-ae-1/prompts/prompt_final.txt
DUMMY_PRODUCTS_PATH=data/dummy_products.json

MAX_RECOMMENDED_PRODUCTS=3
```

**Catatan:**
- Gunakan API Key Gemini milik masing-masing.
- Jangan membagikan API Key kepada orang lain.
- File `.env` tidak boleh diunggah ke repository GitHub.
- Gunakan `.env.example` sebagai template konfigurasi.

## Setup dan Cara Menjalankan

### Persyaratan

Pastikan perangkat telah memiliki:

- Python 3.13.4
- Git
- Gemini API Key

### 1. Clone Repository

Buka terminal, kemudian jalankan:

```bash
git clone https://github.com/ASAH-A26-CS146/fastapi-ai.git
```

Masuk ke folder project:

```bash
cd fastapi-ai
```

### 2. Membuat Virtual Environment

Buat virtual environment menggunakan perintah:

```bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

Perbarui pip:

```bash
python -m pip install --upgrade pip
```

Install seluruh dependencies:

```bash
python -m pip install -r requirements.txt
```

### 4. Konfigurasi Environment

Salin file `.env.example` menjadi `.env`.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

Buka file `.env`, kemudian masukkan Gemini API Key milik masing-masing.

```env
GEMINI_API_KEY=API_KEY_MILIK_ANDA
```

Pastikan konfigurasi path model, prompt, dan katalog produk sesuai dengan konfigurasi yang tersedia.

### 5. Menjalankan FastAPI

Jalankan aplikasi menggunakan Uvicorn:

```bash
python -m uvicorn app.main:app --reload
```

Jika berhasil, server akan berjalan pada:

```text
http://127.0.0.1:8000
```

Untuk menghentikan server, tekan `CTRL + C` pada terminal.

## API Documentation

FastAPI menyediakan dokumentasi API secara otomatis.

Setelah server berjalan, dokumentasi dapat diakses melalui:

| Dokumentasi | URL |
|---|---|
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| Root Endpoint | http://127.0.0.1:8000/ |
| Health Check | http://127.0.0.1:8000/health |

## Pengujian API

Pengujian API dapat dilakukan menggunakan Swagger UI atau Postman.

File pengujian Postman tersedia pada folder:

```text
postman/
├── BloomCraft_AI.postman_collection.json
└── BloomCraft_AI.postman_environment.json
```

Import collection dan environment tersebut ke Postman untuk melakukan pengujian endpoint.

Pastikan server FastAPI sudah berjalan sebelum melakukan pengujian.

## Tim Pengembang

| Peran | Nama |
|---|---|
| AI Engineer 1 (NBQ dan LLM) | Nadya Putri Nur Aletta |
| AI Engineer 2 (FastAPI dan Integrasi Backend) | Vihan Rara Agustina |

---

**BloomCraft AI – Capstone Project Asah 2026**