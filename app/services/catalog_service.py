"""Layanan katalog produk buket berbasis CSV dengan tiered matching anti-kosong."""

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.config import settings


REQUIRED_FIELDS = (
    "id",
    "name",
    "occasions",
    "price",
    "color_palette",
    "short_description",
    "is_available",
)

OCCASION_SYNONYMS: Dict[str, str] = {
    "ulang tahun": "ulang_tahun",
    "ultah": "ulang_tahun",
    "birthday": "ulang_tahun",
    "bday": "ulang_tahun",
    "ulang_tahun": "ulang_tahun",
    "graduation": "wisuda",
    "lulus": "wisuda",
    "sidang": "wisuda",
    "wisda": "wisuda",
    "kelulusan": "wisuda",
    "wisuda": "wisuda",
    "anniv": "anniversary",
    "aniv": "anniversary",
    "hari jadi": "anniversary",
    "anniversary": "anniversary",
    "congrats": "selamat",
    "ucapan": "selamat",
    "pembukaan": "selamat",
    "selamat": "selamat",
    "hari ibu": "hari_ibu",
    "hari_ibu": "hari_ibu",
    "mother's day": "hari_ibu",
    "mothers day": "hari_ibu",
    "just because flowers": "just_because_flowers",
    "just_because_flowers": "just_because_flowers",
    "just because": "just_because_flowers",
    "tanpa alasan": "just_because_flowers",
    "valentine": "valentine",
    "hari valentine": "valentine",
    "umum": "umum",
}

COLOR_SYNONYMS: Dict[str, Set[str]] = {
    "soft": {"pastel"},
    "lembut": {"pastel"},
    "kalem": {"pastel"},
    "baby pink": {"pastel", "pink"},
    "lilac": {"pastel", "ungu"},
    "lavender": {"pastel", "ungu"},
    "pastel": {"pastel"},
    "bright": {"cerah"},
    "ngejreng": {"cerah"},
    "segar": {"cerah"},
    "kuning": {"kuning", "cerah"},
    "oranye": {"oranye", "cerah"},
    "orange": {"oranye", "cerah"},
    "cerah": {"cerah"},
    "merah muda": {"pink"},
    "rose": {"pink"},
    "pink": {"pink"},
    "monokrom": {"netral"},
    "putih": {"putih", "netral"},
    "white": {"putih", "netral"},
    "cream": {"cream", "netral"},
    "krem": {"cream", "netral"},
    "beige": {"netral"},
    "netral": {"netral"},
    "merah": {"merah"},
    "red": {"merah"},
    "marun": {"merah", "elegan"},
    "biru": {"biru"},
    "blue": {"biru"},
    "ungu": {"ungu"},
    "purple": {"ungu"},
    "elegan": {"elegan"},
    "yellow": {"kuning", "cerah"},
}

ANY_COLOR_TOKENS = {"bebas", "apa saja", "terserah", "semua", "random", "any"}

_products_cache: Optional[List[Dict[str, Any]]] = None
_catalog_meta: Dict[str, Any] = {
    "catalog_count": 0,
    "unique_ids_valid": False,
}


def normalize_occasion(acara: Optional[str]) -> Optional[str]:
    """Menormalisasi nilai slot acara ke tag katalog standar."""
    if not acara:
        return None
    raw = str(acara).strip().lower()
    if not raw:
        return None
    if raw in OCCASION_SYNONYMS:
        return OCCASION_SYNONYMS[raw]
    for key, canonical in OCCASION_SYNONYMS.items():
        if key in raw:
            return canonical
    return raw.replace(" ", "_")


def normalize_budget(anggaran: Any) -> Optional[int]:
    """Mem-parsing anggaran dari int atau teks ('200rb', 'Rp 200.000', '1,5 juta') menjadi int."""
    if anggaran is None or isinstance(anggaran, bool):
        return None
    if isinstance(anggaran, (int, float)):
        val = int(anggaran)
        return val if val > 0 else None

    raw = str(anggaran).strip().lower()
    if not raw:
        return None

    match_juta = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:jt|juta)\b", raw)
    if match_juta:
        num = float(match_juta.group(1).replace(",", "."))
        val = int(round(num * 1_000_000))
        return val if val > 0 else None

    match_ribu = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:rb|ribu|k)\b", raw)
    if match_ribu:
        num = float(match_ribu.group(1).replace(",", "."))
        val = int(round(num * 1_000))
        return val if val > 0 else None

    digits = re.sub(r"\D", "", raw)
    if not digits:
        return None
    val = int(digits)
    return val if val > 0 else None


def normalize_colors(warna: Optional[str]) -> Tuple[Set[str], Set[str], bool]:
    """Mengembalikan (exact_tokens, expanded_tokens_with_synonyms, is_any_color)."""
    if not warna:
        return set(), set(), False
    raw = str(warna).strip().lower()
    if not raw:
        return set(), set(), False
    if raw in ANY_COLOR_TOKENS or any(tok in raw for tok in ("apa saja", "terserah", "bebas")):
        return set(), set(), True

    exact: Set[str] = set()
    expanded: Set[str] = set()

    for phrase, mapped in COLOR_SYNONYMS.items():
        if phrase in raw:
            exact.add(phrase)
            expanded.update(mapped)

    for token in re.split(r"[\s,/&+|]+", raw):
        token = token.strip()
        if not token or token in {"atau", "dan", "yang", "warna", "nuansa"}:
            continue
        exact.add(token)
        expanded.add(token)
        if token in COLOR_SYNONYMS:
            expanded.update(COLOR_SYNONYMS[token])

    return exact, expanded, False


def _validate_products(items: Any) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        raise ValueError("Format dummy_products.json harus berupa array JSON.")

    seen_ids: Set[str] = set()
    validated: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Item katalog indeks {idx} bukan objek JSON.")

        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            raise ValueError(f"Item katalog indeks {idx} kekurangan field wajib: {missing}")

        pid = str(item["id"]).strip()
        if not pid or " " in pid:
            raise ValueError(f"ID produk tidak valid pada indeks {idx}: {item['id']!r}")
        if pid in seen_ids:
            raise ValueError(f"Ditemukan ID produk duplikat di katalog: {pid!r}")
        seen_ids.add(pid)

        price = int(item["price"])
        if price <= 0:
            raise ValueError(f"Harga produk {pid} harus > 0.")

        normalized_item = dict(item)
        normalized_item["id"] = pid
        normalized_item["occasions"] = [str(o).strip().lower() for o in item["occasions"]]
        normalized_item["color_palette"] = [str(c).strip().lower() for c in item["color_palette"]]
        normalized_item["price"] = price
        normalized_item["is_available"] = bool(item["is_available"])
        validated.append(normalized_item)

    return validated


def _validate_csv_products(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mengubah baris CSV dummy_dataset_buket.csv ke format internal katalog."""
    required_columns = {
        "id", "nama_buket", "deskripsi", "acara",
        "warna", "harga", "stok", "gambar",
    }
    if not rows:
        raise ValueError("Dataset CSV kosong atau tidak memiliki baris produk.")

    missing = required_columns - set(rows[0].keys())
    if missing:
        raise ValueError(f"Kolom wajib CSV tidak ditemukan: {sorted(missing)}")

    products: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for idx, row in enumerate(rows, start=2):
        pid = str(row.get("id", "")).strip()
        if not pid or " " in pid:
            raise ValueError(f"ID produk tidak valid pada baris CSV {idx}: {pid!r}")
        if pid in seen_ids:
            raise ValueError(f"Ditemukan ID produk duplikat di CSV: {pid!r}")
        seen_ids.add(pid)

        try:
            price = int(float(str(row.get("harga", "")).strip()))
            stock = int(float(str(row.get("stok", "")).strip()))
        except (TypeError, ValueError):
            raise ValueError(f"Harga atau stok tidak valid pada baris CSV {idx}.")

        if price <= 0:
            raise ValueError(f"Harga produk {pid} harus lebih dari 0.")
        if stock < 0:
            raise ValueError(f"Stok produk {pid} tidak boleh negatif.")

        occasion_values = [
            normalize_occasion(value.strip())
            for value in re.split(r"[,;|]", str(row.get("acara", "")))
            if value.strip()
        ]
        color_values = [
            value.strip().lower()
            for value in re.split(r"[,;|]", str(row.get("warna", "")))
            if value.strip()
        ]

        products.append({
            "id": pid,
            "name": str(row.get("nama_buket", "")).strip(),
            "occasions": occasion_values,
            "price": price,
            "color_palette": color_values,
            "short_description": str(row.get("deskripsi", "")).strip(),
            "is_available": stock > 0,
            "stock": stock,
            "image": str(row.get("gambar", "")).strip(),
        })

    return _validate_products(products)


def load_products(
    products_path: Optional[Path] = None,
    force_reload: bool = False,
) -> List[Dict[str, Any]]:
    """Memuat katalog CSV (atau JSON lama) sekali ke memori."""
    global _products_cache, _catalog_meta
    if _products_cache is not None and not force_reload:
        return _products_cache

    target_path = Path(products_path or settings.DUMMY_PRODUCTS_PATH)
    suffix = target_path.suffix.lower()

    if suffix == ".csv":
        with target_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            validated = _validate_csv_products(list(reader))
    elif suffix == ".json":
        with target_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
        validated = _validate_products(raw_data)
    else:
        raise ValueError(
            f"Format katalog tidak didukung: {suffix}. Gunakan file .csv atau .json."
        )

    _products_cache = validated
    _catalog_meta = {
        "catalog_count": len(validated),
        "unique_ids_valid": True,
        "source_file": target_path.name,
    }
    return _products_cache


def get_catalog_status() -> Dict[str, Any]:
    """Mengembalikan metadata status katalog yang dimuat saat startup."""
    return dict(_catalog_meta)


def get_available_products(products: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Mengembalikan hanya produk dengan is_available == True."""
    catalog = products if products is not None else load_products()
    return [item for item in catalog if item.get("is_available") is True]


def get_product_by_id(
    product_id: str,
    products: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Mengambil detail produk berdasarkan ID uniknya."""
    catalog = products if products is not None else load_products()
    target = str(product_id).strip()
    for item in catalog:
        if item["id"] == target:
            return item
    return None


def _price_diff(product: Dict[str, Any], budget: Optional[int]) -> int:
    if budget is None:
        return product["price"]
    return abs(product["price"] - budget)


def _dedupe_limit(items: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    seen: Set[str] = set()
    result: List[Dict[str, Any]] = []
    for item in items:
        pid = item["id"]
        if pid not in seen:
            seen.add(pid)
            result.append(item)
            if len(result) >= limit:
                break
    return result


def recommend_products(
    slots: Optional[Dict[str, Any]],
    limit: Optional[int] = None,
    products: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Mencocokkan produk dengan 5-tier matching dan guaranteed non-empty fallback."""
    available = get_available_products(products)
    if not available:
        return []

    max_items = limit if limit is not None else settings.MAX_RECOMMENDED_PRODUCTS
    slots = slots or {}

    occasion = normalize_occasion(slots.get("acara"))
    budget = normalize_budget(slots.get("anggaran"))
    exact_colors, expanded_colors, any_color = normalize_colors(slots.get("warna"))

    def occ_match(p: Dict[str, Any]) -> bool:
        if not occasion:
            return False
        return occasion in p["occasions"] or "umum" in p["occasions"]

    def strict_occ_match(p: Dict[str, Any]) -> bool:
        return bool(occasion) and occasion in p["occasions"]

    def color_exact_match(p: Dict[str, Any]) -> bool:
        if any_color:
            return True
        if not exact_colors:
            return False
        palette = set(p["color_palette"])
        return bool(palette & exact_colors) or bool(palette & expanded_colors)

    def color_synonym_match(p: Dict[str, Any]) -> bool:
        if any_color:
            return True
        if not expanded_colors:
            return False
        return bool(set(p["color_palette"]) & expanded_colors)

    def budget_ok(p: Dict[str, Any], factor: float = 1.0) -> bool:
        if budget is None:
            return True
        return p["price"] <= budget * factor

    # Tier 1: Exact/Strict Match (acara, warna, price <= anggaran)
    if occasion and (exact_colors or any_color):
        tier1 = [
            p for p in available
            if strict_occ_match(p) and color_exact_match(p) and budget_ok(p, 1.0)
        ]
        if tier1:
            tier1.sort(key=lambda p: (_price_diff(p, budget), p["price"]))
            return _dedupe_limit(tier1, max_items)

        # Tier 2: Budget Tolerance +15% & Synonym Match
        tier2 = [
            p for p in available
            if occ_match(p) and color_synonym_match(p) and budget_ok(p, 1.15)
        ]
        if tier2:
            tier2.sort(key=lambda p: (not strict_occ_match(p), _price_diff(p, budget), p["price"]))
            return _dedupe_limit(tier2, max_items)

        # Tier 3: Acara + Warna Match, Urutkan Harga Terdekat
        tier3 = [
            p for p in available
            if occ_match(p) and color_synonym_match(p)
        ]
        if tier3:
            tier3.sort(key=lambda p: (not strict_occ_match(p), _price_diff(p, budget), p["price"]))
            return _dedupe_limit(tier3, max_items)

    # Tier 4: Salah Satu Slot Cocok + Skor Tertinggi & Harga Terdekat
    tier4_scored = []
    for p in available:
        o_hit = 2 if strict_occ_match(p) else (1 if occ_match(p) else 0)
        c_hit = 1 if color_synonym_match(p) else 0
        b_hit = 1 if (budget is not None and p["price"] <= budget) else 0
        score = o_hit + c_hit + b_hit
        if score > 0:
            tier4_scored.append((score, _price_diff(p, budget), p["price"], p))

    if tier4_scored:
        tier4_scored.sort(key=lambda row: (-row[0], row[1], row[2]))
        return _dedupe_limit([row[3] for row in tier4_scored], max_items)

    # Tier 5: Global Fallback Produk Tersedia
    tier5 = sorted(available, key=lambda p: (_price_diff(p, budget), p["price"]))
    return _dedupe_limit(tier5, max_items)
