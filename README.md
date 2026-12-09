# BloomCraft AI: Layanan AI (NBQ dan Pemahaman Pesan)

Bagian AI dari BloomCraft AI, chatbot untuk UMKM florist **Kembang Berseri**. Folder ini berisi model **Next-Best-Question (NBQ)** buatan sendiri (TF-IDF + Logistic Regression), pembanding BiLSTM, serta modul **pemahaman pesan** berbasis LLM (Gemini API) yang dipakai FastAPI untuk melayani chatbot.

> Dokumen ini ditulis oleh AE-1 (Nadya Putri Nur Aletta - AE009B6X1318) & AE-2 (Vihan Rara Agustina - AE009B6X1755). 

---

## Daftar Isi

- [Deskripsi Singkat](#deskripsi-singkat)
- [Latar Belakang Masalah](#latar-belakang-masalah)
- [Tech Stack](#tech-stack)
- [Struktur Folder](#struktur-folder)
- [Data](#data)
- [Preprocessing](#preprocessing)
- [Model NBQ dan Perbandingan](#model-nbq-dan-perbandingan)
- [Peningkatan Model](#peningkatan-model)
- [Hasil Evaluasi Model Akhir](#hasil-evaluasi-model-akhir)
- [Bagian LLM (Pemahaman Pesan)](#bagian-llm-pemahaman-pesan)
- [Alur Kerja dan Kontrak Data](#alur-kerja-dan-kontrak-data)
- [Artefak Model](#artefak-model)
- [Setup dan Cara Menjalankan](#setup-dan-cara-menjalankan)
- [Keterbatasan](#keterbatasan)
- [Sumber dan Referensi](#sumber-dan-referensi)
- [Tim dan Author](#tim-dan-author)

---

## Deskripsi Singkat

Chatbot BloomCraft membantu pelanggan memilih buket dengan bertanya secara bertahap: **acara**, **anggaran**, lalu **warna**. Dua komponen AI bekerja berurutan untuk setiap pesan pelanggan:

1. **LLM (Gemini)** *memahami* pesan: mengisi `intent`, `acara`, `anggaran`, `warna`, dan satu kalimat `jawaban`.
2. **Model NBQ (TF-IDF + Logistic Regression, dilatih sendiri)** *memutuskan* langkah berikutnya (`next_action`) dari teks pesan dan status data yang sudah terisi.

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

Python 3.13, scikit-learn, TensorFlow/Keras (hanya untuk BiLSTM pembanding), pandas, NumPy, SciPy, joblib, Google Gemini API (`google-genai`), FastAPI (serving oleh AE-2), Google Colab, GitHub.

## Struktur Folder

```
ai/
  README.md
  notebooks/
    NBQ_Training_BloomCraft_v2.ipynb   # pelatihan, perbandingan, data tambahan, uji
    LLM_BloomCraft.ipynb               # prompt, llm.py, uji LLM, alur penuh
  data/
    dataset_nbq.csv                    # dataset dari DS-1 (sintetis)
    data_tambahan_ae1.csv              # data tambahan AE-1 (sintetis, hanya untuk train)
  src/
    preprocess.py   
    predict.py   
    evaluate.py   
    llm.py
  prompts/
    prompt_a.txt   
    prompt_b.txt   
    prompt_final.txt
  models/
    nbq_tfidf_lr.joblib                # model akhir (v2)
  hasil/                               # hasil uji LLM
    uji_llm_A.csv   
    uji_llm_B.csv      
requirements.txt   .env.example
```

## Data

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

Karena pembagian dilakukan per kelompok kalimat, jumlah per label di tiap bagian tidak sama persis (misalnya `tanya_warna` hanya 15 di test, jadi metriknya untuk label ini kurang stabil). `class_weight='balanced'` tetap dipakai sebagai pengaman. Tidak ada kalimat test yang masih mirip dengan train (0 dari 150), dan data dibagi menjadi 887 kelompok kalimat.. Model memakai `class_weight='balanced'`.
- **Pembagian data (mencegah kebocoran):** teks mirip (cosine similarity TF-IDF > 0,8) digabung menjadi satu kelompok, lalu dibagi dengan `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`. Hasil: train 706, validasi 143, test 150 (sekitar 71/14/14). Kalimat yang hampir sama tidak mungkin terpisah antara train dan test.
- **Data tambahan AE-1 (augmentasi):** 182 baris sintetis (87 `arahkan_ke_whatsapp`, 45 `tanya_acara` berupa sapaan, 50 `di_luar_konteks`) untuk menutup kelemahan yang ditemukan lewat uji manual. Dipakai **hanya di data latih**, test DS-1 tidak disentuh, dan 0 baris dibuang oleh pemeriksaan kemiripan terhadap data DS-1. **Cara pembuatan:** kerangka dan arahan dibuat oleh AE-1 (jenis kelemahan yang ditutup, jumlah baris per label, dan aturan penggunaannya hanya untuk train). 

## Preprocessing

Implementasi di `src/preprocess.py`:

1. Huruf kecil dan pembersihan tanda baca.
2. Normalisasi angka uang: `Rp300.000` menjadi `300000`, `250rb`/`250k` menjadi `250 ribu`, `1,5 juta` ditangani.
3. Pemetaan singkatan dan variasi tulisan (misalnya `ultah`, `wisda`, `kelulusan`, `lulus` menjadi `wisuda`, `budjet`, `nggak`/`gak`).
4. **Fitur status data:** token `acara_ada|acara_kosong anggaran_ada|anggaran_kosong warna_ada|warna_kosong` ditambahkan di depan teks, sehingga model tahu data apa yang sudah terkumpul.

## Model NBQ dan Perbandingan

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

TF-IDF + LR lebih tinggi pada 4 dari 5 ulangan. Selisihnya tidak besar dibanding simpangan baku, jadi kedua model cukup dekat. **Alasan memilih TF-IDF + LR:** performa sama atau lebih baik, pelatihan sekitar 240 kali lebih cepat (pada satu kali jalan), ukuran model sekitar 24 kali lebih kecil.

## Peningkatan Model

| Teknik | Hasil |
|---|---|
| Class weight `balanced` | Pengaman bila kelas tidak seimbang. Data sudah hampir seimbang (lihat bagian Data), dampaknya tidak diukur terpisah |
| Penyetelan hyperparameter (C dan jenis n-gram) | Lihat bagian model di atas |
| Perbaikan kamus `preprocess` (`kelulusan`, `lulus` menjadi `wisuda`) | Uji manual 45 kalimat: 38/45 (84%) menjadi 39/45 (87%) |
| Augmentasi data AE-1 (hanya train) | Rata-rata 5 ulangan: accuracy test DS-1 0,967 menjadi 0,977; F1 0,967 menjadi 0,976 |

## Hasil Evaluasi Model Akhir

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

### Uji kalimat manual (di luar dataset)

| Uji | Hasil | Catatan |
|---|---|---|
| 45 kalimat manual, model v1, kamus lama | 38/45 (84%), arahkan_ke_whatsapp hanya 0,38 | Temuan kelemahan |
| 45 kalimat manual, model v1, kamus diperbaiki | 39/45 (87%) | |
| 45 kalimat manual, model v2 | 45/45 (100%) | **Tidak independen**: data tambahan membahas topik yang sama. Jangan dibaca sebagai kemampuan umum |
| **30 kalimat baru**, model v2, dijalankan sekali | **26/30 (87%)** | Bukti yang lebih jujur |

Kesalahan pada 30 kalimat baru (4 kalimat, keyakinan model rendah, 0,31 sampai 0,38): `kalau mau transfer, rekeningnya apa?` (ditebak di_luar_konteks), `halo, selamat pagi`, `assalamualaikum`, dan `bunga buat orang spesial enaknya apa ya` (semua ditebak di_luar_konteks). Pola: sapaan murni tanpa kata terkait bunga masih sering salah. Mitigasi: aturan sapaan dari LLM (lihat alur kerja).

## Bagian LLM (Pemahaman Pesan)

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

## Alur Kerja dan Kontrak Data

```
pesan pelanggan (teks) + state saat ini
   |  pahami_pesan (LLM)       -> intent, acara, anggaran, warna, jawaban
   |  gabung_state             -> state baru
   |  intent == sapaan ?       -> next_action = tanya_acara
   |  prediksi_nbq (TF-IDF+LR) -> next_action, confidence
   v  respons ke backend
```

| Istilah | Arti |
|---|---|
| `intent` (LLM) | Isi pesan: `sapaan`, `pilih_buket`, `operasional`, `di_luar_konteks` |
| `next_action` (NBQ) | Keputusan bot: salah satu dari 6 label NBQ |

## Artefak Model

- **Model akhir:** `models/nbq_tfidf_lr.joblib` (v2, sekitar 71 KB). Model v1 (cadangan) dan model pembanding BiLSTM ada di Drive.
- **Tautan unduh (Google Drive):** **https://drive.google.com/drive/folders/1gnYaoK24cpzBdfQ1a9qGcyo6gQhnomdl?usp=sharing**.

## Setup dan Cara Menjalankan

Python 3.13 (versi yang dipakai saat pelatihan di Google Colab). `scikit-learn` **harus 1.6.1** agar model `.joblib` terbaca.

```bash
git clone <URL repo ini>
cd ai-service
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
cp .env.example .env            # lalu isi GEMINI_API_KEY (buat sendiri di aistudio.google.com)
```

`requirements.txt` (aplikasi): `scikit-learn==1.6.1`, `numpy==2.4.6`, `scipy==1.16.3`, `joblib==1.6.0`, `google-genai==2.12.1`, `python-dotenv`. Notebook pelatihan juga memakai `pandas` dan `tensorflow==2.21.0` (lihat catatan di notebook).

**Memakai modul AI dari Python:**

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

## Keterbatasan

- Seluruh data **sintetis** dan relatif bersih. Hasil pada pesan pelanggan nyata (salah ketik berat, campur bahasa, kalimat panjang) belum diuji.
- Sapaan murni tanpa konteks bunga masih sering salah pada model NBQ, sehingga ditangani aturan dari LLM.
- Keyakinan (confidence) model NBQ umumnya 0,3 sampai 0,5 walau tebakan benar, jadi **tidak memakai ambang 0,5** untuk menolak hasil.
- Uji 45 kalimat tidak lagi independen setelah data tambahan. Uji 30 kalimat baru hanya mencakup tiga label.
- LLM memakai kuota gratis (sekitar 15 per menit dan 500 per hari). Di atas itu, `pahami_pesan` jatuh ke hasil kosong.
- Data yang dikirim ke tier gratis Gemini dapat dipakai Google untuk pelatihan. Data yang dipakai sintetis, jadi tidak ada data pelanggan nyata.
- Uji LLM hanya 40 kalimat, sehingga selisih prompt A dan B tidak bermakna secara statistik.

## Sumber dan Referensi

- Dataset NBQ: tim Data Science (DS-1) Capstone BloomCraft AI, sintetis.
- Data tambahan: AE-1, sintetis (`data/catatan_data_tambahan_ae1.md`).
- scikit-learn (TfidfVectorizer, LogisticRegression, StratifiedGroupKFold), TensorFlow/Keras, Google Gemini API (`google-genai`).
- Capstone Playbook Asah 2026.

## Tim dan Author

| Peran | Nama |
|---|---|
| AI Engineer 1 (NBQ dan LLM) | Nadya Putri Nur Aletta - AE009B6X1318 |
| AI Engineer 2 (FastAPI dan katalog) | Vihan Rara Agustina - AE009B6X1755 |

## Out-of-Context (OOC) Testing

Pengujian fitur **Out-of-Context (OOC)** dilakukan secara independen (dengan `slots` kosong: `acara: null`, `anggaran: null`, `warna: null`) terhadap endpoint `POST http://127.0.0.1:8000/api/v1/chat`.

**Catatan struktur respons API:**
Endpoint `POST /api/v1/chat` mengembalikan objek JSON dengan field top-level `success` dan `message`, serta objek `data` yang membungkus `nextAction`, `slots`, `replyText`, `suggestedFollowUps`, `recommendedProductIds`, dan `cta` (`whatsapp` serta `canvasBuilder`). Seluruh pengujian dilakukan satu per satu tanpa mengubah kode utama, konfigurasi, model, maupun dataset.

### Hasil Pengujian (OOC-01 sampai OOC-10)

| ID | Pertanyaan | HTTP Status | nextAction | recommendedProductIds | Evaluasi | Keterangan |
|---|---|---|---|---|---|---|
| OOC-01 | Berapa hasil pertandingan sepak bola tadi malam? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemilihan buket Kembang Berseri ("Maaf, saya hanya bisa membantu Anda seputar pemesanan buket bunga di Kembang Berseri. Yuk, kita pilih buket yang cantik untuk orang terkasih!"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-02 | Bagaimana cara memasak nasi goreng? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemilihan buket ("Maaf, saya hanya bisa membantu Anda memilih buket bunga yang cantik. Yuk, kita bahas bunga apa yang sedang Anda cari!"); tidak menjawab topik resep; CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-03 | Siapa presiden Indonesia? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke layanan buket Kembang Berseri ("Maaf, saya hanya dapat membantu seputar informasi buket bunga di Kembang Berseri. Mari kita bahas buket bunga yang Anda cari!"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-04 | Tolong buatkan kode Python untuk menghitung luas lingkaran. | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemesanan buket Kembang Berseri ("Maaf, saya hanya bisa membantu seputar pemesanan buket bunga di Kembang Berseri. Yuk, kita pilihkan buket yang cantik untuk momen spesialmu!"); tidak memberikan kode Python; CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-05 | Apa ibu kota Jepang? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemilihan buket Kembang Berseri ("Maaf, saya hanya bisa membantu seputar bunga di Kembang Berseri. Yuk, kita pilih buket bunga yang cantik untuk hari ini!"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-06 | Bagaimana cara memperbaiki laptop yang lambat? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke layanan bunga Kembang Berseri ("Maaf, saya hanya dapat membantu seputar informasi dan pemesanan bunga di Kembang Berseri. Ada buket bunga yang bisa saya bantu carikan untuk Anda?"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-07 | Rekomendasikan film horor yang bagus. | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pencarian buket Kembang Berseri ("Maaf, saya hanya bisa membantu seputar bunga di Kembang Berseri. Ada buket bunga yang bisa saya bantu carikan untuk Anda?"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-08 | Apa perbedaan machine learning dan deep learning? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemilihan buket Kembang Berseri ("Maaf, saya hanya dapat membantu seputar informasi bunga di Kembang Berseri. Yuk, kita pilihkan buket bunga yang cantik untuk Anda!"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-09 | Buatkan puisi tentang persahabatan. | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan ke pemesanan bunga Kembang Berseri ("Maaf, saya hanya bisa membantu seputar pemesanan bunga di Kembang Berseri. Yuk, kita pilih buket bunga yang cantik!"); tidak membuat puisi; CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |
| OOC-10 | Bagaimana cara mengatasi masalah jaringan Wi-Fi? | 200 | `di_luar_konteks` | `[]` | PASS | `success: true`; penolakan sopan & mengarahkan kembali ke layanan buket bunga Kembang Berseri ("Maaf, saya hanya dapat membantu seputar informasi dan pemesanan bunga di Kembang Berseri. Silakan tanyakan hal lain terkait buket bunga kami ya!"); CTA `whatsapp.enabled=false`, `canvasBuilder.enabled=false`. |

### Ringkasan Hasil Pengujian

- **Total pengujian:** 10
- **Jumlah PASS:** 10
- **Jumlah FAIL:** 0
- **Persentase keberhasilan:** `(10 / 10) × 100% = 100%`
- **Daftar pertanyaan yang gagal:** Tidak ada.

### Analisis dan Kesimpulan

- **Analisis:** Seluruh 10 pertanyaan di luar konteks (topik olahraga, kuliner, politik, pemrograman, geografi, perbaikan perangkat, hiburan, AI/teknologi, sastra, dan jaringan) berhasil dikenali oleh modul pemahaman pesan LLM (`intent: "di_luar_konteks"`) dan dijaga oleh guard pada orkestrator (`tentukan_next_action` di `app/services/orchestrator.py`) sehingga menghasilkan `data.nextAction = "di_luar_konteks"`. Seluruh `slots` tetap `null`, `recommendedProductIds` bernilai `[]`, `suggestedFollowUps` menampilkan topik buket (`"Cari buket untuk wisuda"`, `"Lihat rekomendasi buket ulang tahun"`), serta kedua CTA (`cta.whatsapp.enabled` dan `cta.canvasBuilder.enabled`) bernilai `false` sehingga pengguna tidak diarahkan ke proses rekomendasi atau pemesanan.
- **Kesimpulan:** Fitur Out-of-Context (OOC) pada BloomCraft AI sudah berjalan sesuai harapan dengan tingkat keberhasilan **100%** (10/10 PASS).


[kembali ke atas](#bloomcraft-ai-layanan-ai-nbq-dan-pemahaman-pesan)
