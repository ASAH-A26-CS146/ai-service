# BloomCraft AI: Layanan AI untuk Chatbot Kembang Berseri

Repositori ini berisi layanan AI dari **BloomCraft AI**, chatbot rekomendasi buket untuk UMKM florist **Kembang Berseri**. Isinya dua bagian yang bekerja bersama:

- **`ai-ae-1/` (AE-1):** model **Next-Best-Question (NBQ)** buatan sendiri (TF-IDF + Logistic Regression), pembanding BiLSTM, serta modul **pemahaman pesan** berbasis LLM (Gemini API).
- **`app/` (AE-2):** layanan **FastAPI** yang memanggil modul AI (salinan modul AE-1 di `app/ml/`), mencari rekomendasi buket dari katalog, dan melayani chatbot lewat endpoint HTTP.

---

## Daftar Isi

- [Deskripsi Singkat](#deskripsi-singkat)
- [Latar Belakang Masalah](#latar-belakang-masalah)
- [Tech Stack](#tech-stack)
- [Struktur Folder](#struktur-folder)
- [Instalasi dan Penyiapan Environment](#instalasi-dan-penyiapan-environment)
- [Cara Menjalankan Aplikasi](#cara-menjalankan-aplikasi)
- [Petunjuk Penggunaan dan Kontrak API](#petunjuk-penggunaan-dan-kontrak-api)
- [Bagian AI (AE-1)](#bagian-ai-ae-1)
- [Artefak Model](#artefak-model)
- [Pengujian API](#pengujian-api)
- [Keterbatasan](#keterbatasan)
- [Catatan Sebelum Deployment](#catatan-sebelum-deployment)
- [Sumber dan Referensi](#sumber-dan-referensi)
- [Tim dan Author](#tim-dan-author)

---

## Deskripsi Singkat

Chatbot BloomCraft membantu pelanggan memilih buket dengan bertanya secara bertahap: **acara**, **anggaran**, lalu **warna**. Setelah ketiganya terisi, chatbot menampilkan rekomendasi buket dari katalog. Tiga komponen bekerja berurutan untuk setiap pesan pelanggan:

1. **LLM (Gemini)** *memahami* pesan: mengisi `intent`, `acara`, `anggaran`, `warna`, dan satu kalimat `jawaban`.
2. **Model NBQ (TF-IDF + Logistic Regression, dilatih sendiri)** *memutuskan* langkah berikutnya (`next_action`) dari teks pesan dan status data yang sudah terisi.
3. **FastAPI** menyatukan keduanya, menyusun jawaban akhir, dan mencari buket yang cocok di katalog.

LLM **tidak** memutuskan langkah berikutnya. Model utama aplikasi adalah model NBQ buatan sendiri. LLM hanya fitur pendukung.

## Latar Belakang Masalah

- **Mitra UMKM:** Kembang Berseri, usaha florist dan kerajinan kreatif. Produknya: rangkaian bunga kawat bulu (pipe cleaner), bunga artifisial, bunga segar, gantungan kunci kawat bulu, dan workshop merangkai bunga. Pelanggan utamanya anak muda dan mahasiswa di JABODETABEK yang mencari hadiah unik dan personal (wisuda, anniversary, apresiasi).
- **Pengguna sasaran:** pelanggan Kembang Berseri yang mencari buket untuk suatu acara, dan owner/admin toko yang menjawab pelanggan.
- **Sebelum ada solusi:** pemesanan berjalan lewat WhatsApp secara manual. Owner mengelola semuanya sendiri sambil kuliah, sehingga balasan ke pelanggan sering terlambat. Owner berulang kali mengirim katalog, memberi rekomendasi bunga, dan menjawab pertanyaan harga. Pernah ada pesanan mendadak (H-2) yang ditolak karena owner sedang di luar rumah dan tidak bisa memeriksa stok. Akibatnya ada peluang penjualan yang hilang (*lost sales*) dan waktu owner banyak terpakai untuk pekerjaan berulang.
- **Prioritas dari UMKM:** sistem yang membantu pelayanan pelanggan (memberi informasi dan rekomendasi buket sesuai kebutuhan) dan pemasaran. Bagian AI di folder ini menjawab sisi pelayanan: asisten rekomendasi buket.
- **Masalah yang diselesaikan model:** menentukan pertanyaan yang tepat berikutnya dari percakapan yang tidak terstruktur, serta mengalihkan pertanyaan yang tidak bisa dijawab dari katalog (ongkir, pembayaran, stok, jam buka, custom) ke WhatsApp admin, dan menolak pertanyaan di luar konteks toko.

### Enam label NBQ

| Label | Kapan dipakai |
|---|---|
| `tanya_acara` | Acara belum diketahui |
| `tanya_anggaran` | Acara sudah ada, anggaran belum |
| `tanya_warna` | Acara dan anggaran sudah ada, warna belum |
| `tampilkan_rekomendasi` | Acara, anggaran, dan warna sudah ada (`bebas` dihitung terisi) |
| `arahkan_ke_whatsapp` | Pertanyaan yang jawabannya tidak ada di katalog |
| `di_luar_konteks` | Tidak berhubungan dengan toko bunga |

Aturan pelabelan: bila satu pesan memenuhi beberapa kondisi, dipakai urutan prioritas `di_luar_konteks` → `arahkan_ke_whatsapp` → (`tanya_acara` → `tanya_anggaran` → `tanya_warna` → `tampilkan_rekomendasi`, sesuai data yang sudah terisi).

## Tech Stack

Python 3.13, scikit-learn, TensorFlow/Keras (hanya untuk BiLSTM pembanding, di notebook), pandas, NumPy, SciPy, joblib, Google Gemini API (`google-genai`), FastAPI, Uvicorn, python-dotenv, Google Colab, GitHub.

## Struktur Folder

```
ai-service/
├── app/                                        # Layanan FastAPI (AE-2)
│   ├── main.py                                 # Titik masuk aplikasi
│   ├── api/                                    # Lapisan route
│   │   └── v1/
│   │       └── chat.py                         # Endpoint chat
│   ├── core/                                   # Konfigurasi dan logging
│   │   ├── config.py                           # Pengaturan aplikasi (environment)
│   │   └── logging_config.py                   # Konfigurasi logging
│   ├── schemas/
│   │   └── chat.py                             # Skema request dan response chat
│   ├── services/                               # Logika layanan
│   │   ├── catalog_service.py                  # Pencarian buket di katalog
│   │   ├── cta_builder.py                      # Penyusun tombol ajakan (CTA) pada respons
│   │   ├── orchestrator.py                     # Alur utama: LLM, lalu NBQ, lalu rekomendasi
│   │   └── rate_limiter.py                     # Pembatas jumlah pesan per sesi
│   └── ml/                                     # Salinan modul AI yang dipakai aplikasi
│       ├── models/
│       │   └── nbq_tfidf_lr.joblib             # Model NBQ akhir (v2)
│       ├── prompts/
│       │   └── prompt_final.txt                # Instruksi untuk Gemini
│       └── src/
│           ├── evaluate.py                     # Fungsi evaluasi
│           ├── llm.py                          # pahami_pesan dan gabung_state (Gemini)
│           ├── predict.py                      # prediksi_nbq
│           └── preprocess.py                   # Pembersih teks
├── ai-ae-1/                                    # Bagian AI (AE-1): pelatihan, data, dan uji
│   ├── README.md                               # Dokumentasi bagian AE-1
│   ├── requirements.txt                        # Dependensi bagian AE-1
│   ├── data/
│   │   ├── dataset_nbq.csv                     # Dataset NBQ dari DS-1 (sintetis)
│   │   ├── data_tambahan_ae1.csv               # Data tambahan AE-1 (sintetis, hanya untuk train)
│   │   ├── train.csv                           # Data latih
│   │   ├── val.csv                             # Data validasi
│   │   ├── test.csv                            # Data uji
│   │   └── dummy_products.json                 # Data produk contoh
│   ├── hasil/
│   │   ├── uji_llm_A.csv                       # Hasil uji LLM, prompt A
│   │   └── uji_llm_B.csv                       # Hasil uji LLM, prompt B
│   ├── models/
│   │   └── nbq_tfidf_lr.joblib                 # Model NBQ akhir (v2)
│   ├── notebooks/
│   │   ├── LLM_BloomCraft.ipynb                # Prompt, llm.py, uji LLM, alur penuh
│   │   └── NBQ_Training_BloomCraft_v2.ipynb    # Pelatihan, perbandingan, data tambahan, uji
│   ├── prompts/
│   │   ├── prompt_a.txt                        # Prompt A (aturan saja)
│   │   ├── prompt_b.txt                        # Prompt B (aturan + contoh few-shot)
│   │   └── prompt_final.txt                    # Prompt yang dipakai (A)
│   └── src/
│       ├── __init__.py
│       ├── evaluate.py                         # Fungsi evaluasi
│       ├── llm.py                              # pahami_pesan dan gabung_state (Gemini)
│       ├── predict.py                          # prediksi_nbq
│       └── preprocess.py                       # Pembersih teks
├── data/                                       # Data yang dipakai aplikasi
│   ├── dataset_nbq.csv                         # Dataset NBQ dari DS-1 (sintetis)
│   ├── data_tambahan_ae1.csv                   # Data tambahan AE-1 (sintetis)
│   ├── dummy_dataset_buket.csv                 # Katalog contoh untuk uji (katalog aktif dari backend)
│   ├── train.csv                               # Data latih
│   ├── val.csv                                 # Data validasi
│   └── test.csv                                # Data uji
├── deploy/                                     # Konfigurasi deployment
│   ├── bloomcraft-ai.service                   # Unit systemd
│   └── nginx.conf                              # Konfigurasi Nginx
├── postman/                                    # Uji API lewat Postman
│   ├── BloomCraft_AI.postman_collection.json   # Koleksi request
│   └── BloomCraft_AI.postman_environment.json  # Environment Postman
├── tests/
│   └── test_api.py                             # Uji otomatis API
├── .env.example                                # Template variabel environment (salin menjadi .env)
├── .gitignore                                  # Daftar berkas yang tidak masuk Git
├── boundary_testing_anggaran.txt               # Catatan uji batas anggaran
├── docker-compose.yml                          # Konfigurasi Docker Compose
├── Dockerfile                                  # Image untuk deployment
├── main.py                                     # Versi lama; titik masuk aktif: app/main.py
├── readme.txt                                  # Catatan menjalankan layanan (AE-2)
├── requirements.txt                            # Dependensi aplikasi
├── testing.txt                                 # Catatan pengujian
└── README.md                                   # Dokumentasi utama
```

## Instalasi dan Penyiapan Environment

**Persyaratan**

- Python 3.13 (versi yang dipakai saat pengembangan; Python 3.13.4 pada AE-2). Python 3.12 juga berhasil dijalankan
- `pip`
- Gemini API Key (buat sendiri di [aistudio.google.com](https://aistudio.google.com))
- `scikit-learn` **harus 1.6.1** agar model `.joblib` terbaca

**Langkah**

1. **Ambil kode.** Kloning repositori (`git clone <URL repo ini>`) atau unduh ZIP dari GitHub lalu ekstrak. Masuk ke folder proyek:
   ```bash
   cd ai-service
   ```
2. **Buat virtual environment.**
   ```bash
   python -m venv venv
   ```
3. **Aktifkan virtual environment.**
   ```bash
   venv\Scripts\activate          # Windows
   # source venv/bin/activate     # Linux / macOS
   ```
4. **Pasang dependensi.**
   ```bash
   pip install -r requirements.txt
   ```
5. **Atur API key.** Salin `.env.example` menjadi `.env`, lalu isi:
   ```
   GEMINI_API_KEY=API_KEY
   ```
   Periksa juga `.env.example` untuk variabel lain, misalnya `CATALOG_API_URL` (alamat katalog dari backend).

`requirements.txt` berisi paket aplikasi (di antaranya `scikit-learn==1.6.1`, `numpy==2.4.6`, `scipy==1.16.3`, `joblib==1.6.0`, `google-genai==2.12.1`, `python-dotenv`, `pandas`, `fastapi`, `uvicorn`). Notebook pelatihan juga memakai `tensorflow==2.21.0` (lihat catatan di notebook). Jika `numpy` atau `scipy` gagal terpasang, versinya boleh dilonggarkan, tetapi `scikit-learn` tetap 1.6.1.

**Model NBQ:** file model (`ai-ae-1/models/nbq_tfidf_lr.joblib`) sudah ada di repositori. Salinan lain tersedia di Google Drive, lihat bagian [Artefak Model](#artefak-model).

## Cara Menjalankan Aplikasi

Setelah environment aktif dan `.env` terisi, jalankan FastAPI dari folder tempat `main.py` berada:

```bash
uvicorn app.main:app --reload
```

Setelah berjalan, dokumentasi interaktif (Swagger) ada di `http://127.0.0.1:8000/docs`. Dokumentasi online: [ISI LINK SWAGGERHUB].

**Catatan:**

- Pastikan virtual environment aktif dan semua dependensi sudah terpasang sebelum menjalankan Uvicorn.
- Pastikan API key Gemini valid dan koneksi internet tersedia. Bila Gemini gagal, API tetap berjalan dengan kalimat cadangan dan model NBQ.

## Petunjuk Penggunaan dan Kontrak API

### Daftar endpoint

| Method | Path | Fungsi |
|---|---|---|
| GET | `/` | Cek bahwa API berjalan |
| GET | `/health` | Status layanan, model, prompt, dan katalog |
| GET | `/dataset` | Melihat daftar katalog |
| POST | `/api/v1/chat` | Memproses percakapan pelanggan |
| POST | `/api/v1/selection` | Memproses pilihan pop-up pelanggan (acara, anggaran, atau warna) tanpa memanggil LLM |

### `POST /api/v1/chat`

Request:

```json
{
  "session_id": "sesi-001",
  "message": "Saya ingin buket untuk wisuda",
  "slots": {"acara": null, "anggaran": null, "warna": null}
}
```

`session_id` wajib dan dipakai untuk membatasi jumlah pesan per sesi. `message` minimal 1 karakter. Status percakapan (`slots`) dikirim ulang oleh client di setiap request.

Response:

```json
{
  "success": true,
  "message": "Respons AI berhasil dibuat",
  "data": {
    "replyText": "...",
    "suggestedFollowUps": ["..."],
    "recommendedProductIds": [],
    "cta": {
      "whatsapp": {"enabled": false, "label": "...", "templateMessage": "...", "prefilledUrl": null},
      "canvasBuilder": {
        "enabled": false, "label": "...", "actionRoute": null,
        "initialConfig": {"occasion": null, "colorPalette": null, "maxBudget": null, "baseProductId": null}
      }
    },
    "nextAction": "tanya_anggaran",
    "slots": {"acara": "wisuda", "anggaran": null, "warna": null}
  }
}
```

`nextAction` adalah salah satu dari 6 label NBQ. `recommendedProductIds` terisi saat `nextAction` adalah `tampilkan_rekomendasi`.

### `POST /api/v1/selection`

Request:

```json
{
  "field": "anggaran",
  "value": 300000,
  "slots": {"acara": "ulang tahun", "anggaran": null, "warna": null},
  "sessionId": "sesi-001"
}
```

`field` harus salah satu dari `acara`, `anggaran`, `warna`. Anggaran di bawah 1.000 ditolak (HTTP 400). Bentuk response sama dengan `/api/v1/chat`.

### Isi data

| Istilah | Arti |
|---|---|
| `slots.acara` | Salah satu dari: anniversary, ulang tahun, wisuda, just because flowers, hari ibu, valentine, atau `null` |
| `slots.anggaran` | Angka bulat (rupiah) atau `null` |
| `slots.warna` | Teks (boleh `bebas`) atau `null` |
| `nextAction` (dari NBQ) | Keputusan bot: `tanya_acara`, `tanya_anggaran`, `tanya_warna`, `tampilkan_rekomendasi`, `arahkan_ke_whatsapp`, `di_luar_konteks` |

### Kode status

- `200`: berhasil.
- `400`: input tidak valid pada `/api/v1/selection` (misalnya `field` tidak dikenal atau anggaran di bawah batas minimum).
- `422`: validasi request gagal (misalnya `message` kosong, error `string_too_short`).

## Bagian AI (AE-1)

Bagian ini menjelaskan model NBQ dan modul LLM yang dibuat AE-1. Modul dipakai FastAPI lewat `pahami_pesan`, `gabung_state`, dan `prediksi_nbq`.

### Data

- **Sumber:** `dataset_nbq` dari tim Data Science (DS-1), **data sintetis** (bukan data operasional nyata UMKM). Kolom: `id; teks; acara; anggaran; warna; label_nbq; sumber`. Satu baris = satu pesan pelanggan. Kolom `acara/anggaran/warna` berisi apa yang disebut di pesan itu (kosong bila tidak disebut).
- **Ukuran:** 1.000 baris, 999 setelah pembersihan duplikat. Enam acara resmi: anniversary, ulang tahun, wisuda, just because flowers, hari ibu, valentine.
- **Keseimbangan kelas:** data hampir seimbang, setiap label sekitar 16,5-16,7% dari 999 baris.

| Label | Jumlah | Persen | Train | Val | Test |
|---|---|---|---|---|---|
| arahkan_ke_whatsapp | 165 | 16,5% | 112 | 31 | 22 |
| di_luar_konteks | 166 | 16,6% | 121 | 19 | 26 |
| tampilkan_rekomendasi | 167 | 16,7% | 119 | 20 | 28 |
| tanya_acara | 167 | 16,7% | 113 | 20 | 34 |
| tanya_anggaran | 167 | 16,7% | 117 | 25 | 25 |
| tanya_warna | 167 | 16,7% | 124 | 28 | 15 |

Karena pembagian dilakukan per kelompok kalimat, jumlah per label di tiap bagian tidak sama persis (misalnya `tanya_warna` hanya 15 di test, jadi metriknya untuk label ini kurang stabil). `class_weight='balanced'` tetap dipakai sebagai pengaman. Tidak ada kalimat test yang masih mirip dengan train (0 dari 150), dan data dibagi menjadi 887 kelompok kalimat.

- **Pembagian data (mencegah kebocoran):** teks mirip (cosine similarity TF-IDF > 0,8) digabung menjadi satu kelompok, lalu dibagi dengan `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`. Hasil: train 706, validasi 143, test 150 (sekitar 71/14/14). Kalimat yang hampir sama tidak mungkin terpisah antara train dan test.
- **Data tambahan AE-1 (augmentasi):** 182 baris sintetis (87 `arahkan_ke_whatsapp`, 45 `tanya_acara` berupa sapaan, 50 `di_luar_konteks`) untuk menutup kelemahan yang ditemukan lewat uji manual. Dipakai **hanya di data latih**, test DS-1 tidak disentuh, dan 0 baris dibuang oleh pemeriksaan kemiripan terhadap data DS-1. 

### Preprocessing

Implementasi di `src/preprocess.py`:

1. Huruf kecil dan pembersihan tanda baca.
2. Normalisasi angka uang: `Rp300.000` menjadi `300000`, `250rb`/`250k` menjadi `250 ribu`, `1,5 juta` ditangani.
3. Pemetaan singkatan dan variasi tulisan (misalnya `ultah`, `wisda`, `kelulusan`, `lulus` menjadi `wisuda`, `budjet`, `nggak`/`gak`).
4. **Fitur status data:** token `acara_ada|acara_kosong anggaran_ada|anggaran_kosong warna_ada|warna_kosong` ditambahkan di depan teks, sehingga model tahu data apa yang sudah terkumpul.

### Model NBQ dan Perbandingan

Dua model dibandingkan dengan **data, split, dan metrik yang sama** (accuracy, macro precision, macro recall, macro F1):

- **Model utama:** `TfidfVectorizer` + `LogisticRegression(class_weight='balanced')`. Penyetelan pada data validasi: C ∈ {0,5; 1; 5; 10} × representasi {word (1,1); word (1,2); char_wb (2,4)}. Dipilih word (1,1) dengan C = 0,5 (beberapa konfigurasi seri di validasi 0,986, dipilih yang paling sederhana).
- **Pembanding:** BiLSTM (`TextVectorization(3000, 30)` → `Embedding(3000, 32)` → `Bidirectional(LSTM 32)` → `Dropout 0,3` → `Dense softmax`, `EarlyStopping(patience=3)`).

**Satu kali jalan (test 150 baris):**

| Model | Accuracy | F1 macro | Waktu latih | Ukuran |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,9467 | 0,9485 | 0,10 detik | 58 KB |
| BiLSTM | 0,8933 | 0,8924 | 23,7 detik | 1.384 KB |

**Diulang 5 kali dengan seed berbeda** (42, 7, 21, 99, 123), karena satu kali jalan bisa kebetulan:

| Model | Accuracy (rata-rata ± std) | F1 macro (rata-rata ± std) |
|---|---|---|
| TF-IDF + Logistic Regression | 0,9673 ± 0,0211 | 0,9668 ± 0,0202 |
| BiLSTM | 0,9546 ± 0,0218 | 0,9528 ± 0,0215 |

TF-IDF + LR lebih tinggi pada 4 dari 5 ulangan. Selisihnya tidak besar dibanding simpangan baku, jadi kedua model cukup dekat. **Alasan memilih TF-IDF + LR:** performa sama atau lebih baik serta pelatihan sekitar 240 kali lebih cepat (pada satu kali jalan), ukuran model sekitar 24 kali lebih kecil.

### Peningkatan Model

| Teknik | Hasil |
|---|---|
| Class weight `balanced` | Pengaman bila kelas tidak seimbang. Data sudah hampir seimbang (lihat bagian Data), dampaknya tidak diukur terpisah |
| Penyetelan hyperparameter (C dan jenis n-gram) | Lihat bagian model di atas |
| Perbaikan kamus `preprocess` (`kelulusan`, `lulus` menjadi `wisuda`) | Uji manual 45 kalimat: 38/45 (84%) menjadi 39/45 (87%) |
| Augmentasi data AE-1 (hanya train) | Rata-rata 5 ulangan: accuracy test DS-1 0,967 menjadi 0,977; F1 0,967 menjadi 0,976 |

### Hasil Evaluasi Model Akhir

Model akhir (**v2**) = TF-IDF + LR dilatih pada train DS-1 + data tambahan AE-1, **diuji pada test DS-1 yang tidak berubah**:

- Accuracy **0,9600**, precision macro 0,9582, recall macro 0,9636, F1 macro **0,9601** (model v1: accuracy 0,9400, F1 0,9416).

| Label | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| arahkan_ke_whatsapp | 1,00 | 0,95 | 0,98 | 22 |
| di_luar_konteks | 0,96 | 0,96 | 0,96 | 26 |
| tampilkan_rekomendasi | 0,96 | 0,96 | 0,96 | 28 |
| tanya_acara | 0,94 | 0,94 | 0,94 | 34 |
| tanya_anggaran | 1,00 | 0,96 | 0,98 | 25 |
| tanya_warna | 0,88 | 1,00 | 0,94 | 15 |

#### Uji kalimat manual (di luar dataset)

| Uji | Hasil | Catatan |
|---|---|---|
| 45 kalimat manual, model v1, kamus lama | 38/45 (84%), arahkan_ke_whatsapp hanya 0,38 | Menunjukkan kelemahan model |
| 45 kalimat manual, model v1, kamus diperbaiki | 39/45 (87%) | |
| 45 kalimat manual, model v2 | 45/45 (100%) | **Tidak independen:** topiknya sama dengan data tambahan, sehingga tidak mewakili kemampuan umum model |
| **30 kalimat baru**, model v2, dijalankan sekali | **26/30 (87%)** | Pengujian yang lebih independen karena kalimatnya belum pernah dipakai untuk melatih model |

Kesalahan pada 30 kalimat baru (4 kalimat, keyakinan model rendah, 0,31 sampai 0,38): `kalau mau transfer, rekeningnya apa?` (ditebak di_luar_konteks), `halo, selamat pagi`, `assalamualaikum`, dan `bunga buat orang spesial enaknya apa ya` (semua ditebak di_luar_konteks). Pola: sapaan murni tanpa kata terkait bunga masih sering salah. Mitigasi: aturan sapaan dari LLM (lihat alur kerja).

### Bagian LLM (Pemahaman Pesan)

- **Penyedia dan model:** Google Gemini lewat Google AI Studio, model **`gemini-3.5-flash-lite`**, library `google-genai`. `temperature = 0,1`, balasan berformat JSON.
- **Kenapa model ini:** batas gratis sekitar 15 permintaan per menit dan 500 per hari. `gemini-2.5-flash` sudah tidak tersedia untuk akun baru, dan `gemini-3.8-flash` hanya mendapat 5 permintaan per menit dan 20 per hari, tidak cukup untuk uji.
- **Keluaran:** `intent` (`sapaan`, `pilih_buket`, `operasional`, `di_luar_konteks`), `acara` (salah satu dari 6 resmi), `anggaran` (angka bulat), `warna` (termasuk `bebas`), `jawaban` (maksimal 2 kalimat, tidak bertanya, tidak menjanjikan stok atau ongkir).
- **Penjaga mutu (`validasi`):** intent harus dari 4 pilihan, acara harus dari 6 resmi, anggaran harus angka, bila tidak diisi kosong. Penggabungan data lama dan baru (`gabung_state`) dikerjakan kode, bukan LLM.
- **Perbandingan prompt:** prompt **A** (aturan saja) vs prompt **B** (aturan + 5 contoh few-shot). Diuji pada **40 kalimat** (30 biasa, 10 di luar konteks termasuk satu percobaan *prompt injection*) dengan kunci jawaban ditulis sebelum menjalankan model.

| Metrik | Prompt A | Prompt B |
|---|---|---|
| Akurasi intent | 1,000 | 1,000 |
| Akurasi acara | 1,000 | 0,975 |
| Akurasi anggaran | 1,000 | 1,000 |
| Akurasi warna | 1,000 | 1,000 |
| Panggilan gagal | 0 | 0 |
| Relevansi jawaban (penilaian manual, 10 sampel) | 10/10 | 10/10 |

**Keputusan:** prompt A dipilih. Kedua prompt setara pada 40 kalimat ini (selisih 1 dari 40 pada acara di B), jadi uji ini tidak bisa membedakan keduanya. Sesuai aturan yang ditetapkan sebelum melihat hasil (bila seri, pilih yang lebih ringkas), A dipakai sebagai `prompt_final.txt`.

**Catatan pengujian:**
- Pengujian dijalankan **dua kali**. Percobaan pertama, dilakukan dengan `gemini-3.8-flash` namun gagal karena kuota harian.
- **Uji pertanyaan di luar konteks:** 10 pertanyaan (kode Python, cuaca, harga emas, resep, terjemahan, perintah mengabaikan aturan, dll.) semuanya dikenali `di_luar_konteks` dan ditolak dengan sopan.
- **Penanganan kegagalan:** bila LLM gagal (kuota, jaringan, JSON rusak), `pahami_pesan` tidak error. Hasilnya `intent = "tidak_jelas"`, semua isian kosong, `jawaban` kosong, sehingga aplikasi tetap berjalan dengan model NBQ.

### Alur Kerja

```
pesan pelanggan (teks) + state saat ini
   |  pahami_pesan (LLM)       -> intent, acara, anggaran, warna, jawaban
   |  gabung_state             -> state baru
   |  intent == sapaan ?       -> next_action = tanya_acara
   |  prediksi_nbq (TF-IDF+LR) -> next_action, confidence
   v  FastAPI menyusun jawaban + mencari rekomendasi buket
```

| Istilah | Arti |
|---|---|
| `intent` (LLM) | Isi pesan: `sapaan`, `pilih_buket`, `operasional`, `di_luar_konteks` |
| `next_action` (NBQ) | Keputusan bot: salah satu dari 6 label NBQ |

### Memakai Modul AI dari Python

Selain lewat FastAPI, modul AE-1 bisa dipanggil langsung:

```python
from dotenv import load_dotenv
load_dotenv()

import src.llm as llm
from src.llm import pahami_pesan, gabung_state
from src.predict import prediksi_nbq

llm.JEDA_DETIK = 0   # jeda 5 detik hanya untuk uji di notebook

state = {"acara": None, "anggaran": None, "warna": None}
hasil = pahami_pesan("cari buket buat ultah mama, budget 300rb", state)
state = gabung_state(state, hasil)
nbq = prediksi_nbq("cari buket buat ultah mama, budget 300rb",
                   acara_terisi=state["acara"] is not None,
                   anggaran_terisi=state["anggaran"] is not None,
                   warna_terisi=state["warna"] is not None)
print(nbq)   # {'next_action': 'tanya_warna', 'confidence': ...}
```

**Menjalankan ulang pelatihan dan uji:** buka notebook di Google Colab, siapkan folder Drive sesuai petunjuk di sel awal, lalu `Runtime → Run all`. Untuk notebook LLM, simpan `GEMINI_API_KEY` di Colab Secrets (jangan di dalam sel kode).

## Artefak Model

- **Model akhir:** `models/nbq_tfidf_lr.joblib` (v2, sekitar 58 KB). Model v1 (cadangan) dan model pembanding BiLSTM ada di Drive.
- **Tautan unduh (Google Drive):** **https://drive.google.com/drive/folders/1gnYaoK24cpzBdfQ1a9qGcyo6gQhnomdl?usp=sharing**.

## Pengujian API

Pengujian dilakukan manual lewat Swagger lokal. Rincian ada di `testing.txt` (TC-01 sampai TC-11) dan `boundary_testing_anggaran.txt` (BT-01 sampai BT-08).

| Pengujian | Hasil |
|---|---|
| Uji API (TC-01 sampai TC-11) | 9 lulus, 1 sebagian (TC-09: `nextAction` kustomisasi berbeda dari harapan), 1 belum (TC-06: produk alternatif belum tersedia) |
| Boundary testing anggaran (BT-01 sampai BT-08) | 2 lulus, 4 gagal, 3 perlu ditinjau. Rincian temuan ada di bagian Keterbatasan |

## Keterbatasan

- Sapaan murni tanpa konteks bunga masih sering salah pada model NBQ, sehingga ditangani aturan dari LLM.
- Keyakinan (confidence) model NBQ umumnya 0,3 sampai 0,5 walau tebakan benar, jadi **tidak memakai ambang 0,5** untuk menolak hasil.
- Uji 45 kalimat tidak lagi independen setelah data tambahan. Uji 30 kalimat baru hanya mencakup tiga label.
- LLM memakai kuota gratis (sekitar 15 per menit dan 500 per hari). Di atas itu, `pahami_pesan` jatuh ke hasil kosong.
- Data yang dikirim ke tier gratis Gemini dapat dipakai Google untuk pelatihan. Data yang dipakai sintetis, jadi tidak ada data pelanggan nyata.
- Uji LLM hanya 40 kalimat, sehingga selisih prompt A dan B tidak bermakna secara statistik.
- Rekomendasi buket memakai filter berbasis aturan (acara, warna, anggaran) pada katalog yang diambil dari backend, bukan model terlatih. Kualitas rekomendasi bergantung pada kelengkapan data katalog (acara, warna, harga) di backend.
- Pada jalur pesan, `llm.py` menjadikan anggaran negatif, nol, atau di bawah 1.000 kosong dan membuang desimal. Namun Gemini dapat mengekstrak angka negatif dalam pesan (misalnya "budget -50000") menjadi positif sebelum sampai ke validasi.
- Pada jalur slot, FastAPI (`normalize_budget`) belum menerapkan batas minimum dan maksimum. Anggaran sangat kecil (misalnya Rp 1) atau string negatif ("-50000") masih diterima, dan sistem tetap menampilkan rekomendasi terdekat yang bisa melebihi anggaran.
- Rekomendasi sengaja tidak pernah kosong: jika tidak ada produk yang sesuai acara, warna, dan anggaran, sistem menurunkan syarat bertahap sehingga produk yang tampil bisa melebihi anggaran.
- Jika backend katalog tidak terjangkau saat layanan pertama kali menyala, katalog kosong dan rekomendasi kosong sampai backend bisa dijangkau lagi.
- Produk alternatif ("tampilkan pilihan lainnya") belum tersedia: permintaan berulang dapat menampilkan produk yang sama.

## Catatan Sebelum Deployment

Implementasi sekarang masih memakai penyimpanan *in-memory* (`app.state.session_message_counts`) untuk membatasi jumlah pesan per sesi. Untuk deployment perlu dipertimbangkan:

- **Redis** agar penghitung tidak hilang saat server restart.
- **Atomic counter** agar aman ketika beberapa request masuk bersamaan.
- **Masa kedaluwarsa sesi** agar data penghitung tidak terus menumpuk.

Untuk saat ini, fitur 20 pesan per sesi sudah berhasil diuji pada lingkungan lokal.

## Sumber dan Referensi

- Dataset NBQ: tim Data Science (DS-1) Capstone BloomCraft AI, sintetis.
- Data tambahan: AE-1, sintetis (`data/data_tambahan_ae1.csv`).
- scikit-learn (TfidfVectorizer, LogisticRegression, StratifiedGroupKFold), TensorFlow/Keras, Google Gemini API (`google-genai`).
- Capstone Playbook Asah 2026.

## Tim dan Author

Kelompok **A26-CS146**

| Peran | Nama | ID |
|---|---|---|
| AI Engineer 1 (NBQ dan LLM) | Nadya Putri Nur Aletta | AE009B6X1318 |
| AI Engineer 2 (FastAPI dan katalog) | Vihan Rara Agustina | AE009B6X1755 |

[kembali ke atas](#bloomcraft-ai-layanan-ai-untuk-chatbot-kembang-berseri)
