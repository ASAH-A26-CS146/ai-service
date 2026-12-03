
import pandas as pd

from ai_ae_2.core.config import settings


# ==========================================
# KONFIGURASI DATASET
# ==========================================

KOLOM_WAJIB = [
    "id",
    "nama_buket",
    "deskripsi",
    "acara",
    "warna",
    "harga",
    "stok",
    "gambar"
]

_produk_df = None


# ==========================================
# NORMALISASI PREFERENSI
# ==========================================

SINONIM_ACARA = {
    "kelulusan": "wisuda",
    "lulus": "wisuda",
    "graduation": "wisuda",
    "ultah": "ulang tahun",
    "birthday": "ulang tahun",
    "anniversary": "anniversary",
    "hari ibu": "hari ibu"
}

SINONIM_WARNA = {
    "red": "merah",
    "white": "putih",
    "pink": "pink",
    "blue": "biru",
    "yellow": "kuning"
}


def normalize_event(acara):
    if not acara:
        return None

    acara = str(acara).strip().lower()
    return SINONIM_ACARA.get(acara, acara)


def normalize_color(warna):
    if not warna:
        return None

    warna = str(warna).strip().lower()
    return SINONIM_WARNA.get(warna, warna)


def normalize_budget(anggaran):
    if anggaran is None:
        return None

    if isinstance(anggaran, bool):
        return None

    if isinstance(anggaran, str):
        angka = "".join(char for char in anggaran if char.isdigit())
        return int(angka) if angka else None

    try:
        return int(anggaran)
    except (TypeError, ValueError):
        return None


# ==========================================
# MEMUAT DATASET
# ==========================================

def load_products():
    global _produk_df

    if _produk_df is not None:
        return _produk_df

    df = pd.read_csv(settings.PRODUCTS_PATH)

    kolom_hilang = [
        kolom for kolom in KOLOM_WAJIB
        if kolom not in df.columns
    ]

    if kolom_hilang:
        raise ValueError(
            f"Kolom dataset tidak ditemukan: {kolom_hilang}"
        )

    df["acara"] = df["acara"].fillna("").astype(str).str.lower()
    df["warna"] = df["warna"].fillna("").astype(str).str.lower()
    df["harga"] = pd.to_numeric(df["harga"], errors="coerce").fillna(0)
    df["stok"] = pd.to_numeric(df["stok"], errors="coerce").fillna(0)

    _produk_df = df

    return _produk_df


# ==========================================
# MENGAMBIL PRODUK TERSEDIA
# ==========================================

def get_available_products():
    df = load_products()

    return df[df["stok"] > 0].copy()


# ==========================================
# MENCARI PRODUK BERDASARKAN ID
# ==========================================

def get_product_by_id(product_id):
    df = load_products()

    hasil = df[
        (df["id"].astype(str) == str(product_id)) &
        (df["stok"] > 0)
    ]

    if hasil.empty:
        return None

    return hasil.iloc[0].to_dict()


# ==========================================
# REKOMENDASI PRODUK
# ==========================================

def recommend_products(slots, limit=None):

    df = get_available_products()

    if df.empty:
        return []

    acara = normalize_event(slots.get("acara"))
    warna = normalize_color(slots.get("warna"))
    anggaran = normalize_budget(slots.get("anggaran"))

    # Filter awal berdasarkan acara dan warna
    hasil = df.copy()

    if acara:
        hasil["cocok_acara"] = hasil["acara"] == acara
    else:
        hasil["cocok_acara"] = False

    if warna:
        hasil["cocok_warna"] = hasil["warna"] == warna
    else:
        hasil["cocok_warna"] = False

    # Menghitung tingkat kecocokan
    hasil["jumlah_cocok"] = (
        hasil["cocok_acara"].astype(int) +
        hasil["cocok_warna"].astype(int)
    )

    # Selisih harga dari anggaran
    if anggaran:
        hasil["selisih_harga"] = (hasil["harga"] - anggaran).abs()
    else:
        hasil["selisih_harga"] = 0

    # TIER 1: Acara, warna, dan anggaran sesuai
    if acara and warna and anggaran:
        tier = hasil[
            (hasil["cocok_acara"]) &
            (hasil["cocok_warna"]) &
            (hasil["harga"] <= anggaran)
        ]

        # TIER 2: Acara dan warna sesuai,
        # toleransi anggaran maksimal 15%
        if tier.empty:
            tier = hasil[
                (hasil["cocok_acara"]) &
                (hasil["cocok_warna"]) &
                (hasil["harga"] <= anggaran * 1.15)
            ]

        # TIER 3: Acara dan warna sesuai,
        # pilih harga terdekat
        if tier.empty:
            tier = hasil[
                (hasil["cocok_acara"]) &
                (hasil["cocok_warna"])
            ]

    # TIER 4: Minimal satu preferensi cocok
    else:
        tier = hasil[hasil["jumlah_cocok"] > 0]

    # TIER 5: Jika tidak ada kecocokan,
    # tampilkan produk tersedia sebagai alternatif
    if tier.empty:
        tier = hasil

    # Urutkan berdasarkan kecocokan dan harga
    tier = tier.sort_values(
        by=["jumlah_cocok", "selisih_harga", "harga"],
        ascending=[False, True, True]
    )

    if limit is None:
        limit = settings.MAX_RECOMMENDED_PRODUCTS

    # Pastikan ID produk berupa string
    produk = tier.head(limit).copy()
    produk["id"] = produk["id"].astype(str)

    return produk[
        KOLOM_WAJIB
    ].to_dict(orient="records")


# ==========================================
# MENGAMBIL PRODUK BERDASARKAN DAFTAR ID
# ==========================================

def get_products_by_ids(product_ids):

    df = load_products()

    hasil = df[
        (df["id"].astype(str).isin(
            [str(pid) for pid in product_ids]
        )) &
        (df["stok"] > 0)
    ]

    return hasil.to_dict(orient="records")
