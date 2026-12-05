"""Layanan katalog produk buket dinamis (Single Source of Truth dari GET /api/v1/catalog + cache TTL + fallback lokal)."""

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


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

_catalog_lock = threading.Lock()
_products_cache: Optional[List[Dict[str, Any]]] = None
_catalog_fetched_at: float = 0.0
_catalog_meta: Dict[str, Any] = {
    "catalog_count": 0,
    "unique_ids_valid": False,
    "catalog_source": "fallback_local",
}


def clear_catalog_cache() -> None:
    """Mengosongkan cache katalog produk di memori (berguna untuk pengujian otomatis)."""
    global _products_cache, _catalog_fetched_at, _catalog_meta
    with _catalog_lock:
        _products_cache = None
        _catalog_fetched_at = 0.0
        _catalog_meta = {
            "catalog_count": 0,
            "unique_ids_valid": False,
            "catalog_source": "fallback_local",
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


def _map_backend_product(item: Any) -> Optional[Dict[str, Any]]:
    """Memetakan objek CatalogProduct dari GET /api/v1/catalog Express ke format internal ai-service."""
    if not isinstance(item, dict):
        return None

    pid = str(item.get("id") or "").strip()
    name = str(item.get("name") or "").strip()
    if not pid or not name:
        return None

    raw_discount = item.get("discountPrice")
    raw_price = item.get("price")
    effective_price = 0
    for candidate in (raw_discount, raw_price):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and int(candidate) > 0:
            effective_price = int(candidate)
            break
    if effective_price <= 0:
        return None

    raw_occasions: List[str] = []
    if isinstance(item.get("occasion"), list):
        raw_occasions.extend(str(o) for o in item["occasion"] if o)
    elif isinstance(item.get("occasions"), list):
        raw_occasions.extend(str(o) for o in item["occasions"] if o)
    if item.get("category"):
        raw_occasions.append(str(item["category"]))

    occasions: List[str] = []
    for raw_occ in raw_occasions:
        norm = normalize_occasion(raw_occ)
        if norm and norm not in occasions:
            occasions.append(norm)
    if not occasions:
        occasions = ["umum"]

    raw_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
    tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()]

    color_sources: List[str] = []
    if isinstance(item.get("color_palette"), list):
        color_sources.extend(str(c) for c in item["color_palette"] if c)
    if item.get("wrappingColor"):
        color_sources.append(str(item["wrappingColor"]))
    color_sources.extend(tags)
    color_sources.append(name)

    color_set: Set[str] = set()
    for src in color_sources:
        exact, expanded, _ = normalize_colors(src)
        color_set.update(exact)
        color_set.update(expanded)
    color_palette = sorted(color_set) if color_set else ["netral"]

    short_desc = str(
        item.get("shortDescription")
        or item.get("short_description")
        or item.get("description")
        or name
    ).strip()

    is_available = (
        bool(item["isActive"])
        if "isActive" in item
        else bool(item.get("is_available", True))
    )

    wrapping_raw = str(item.get("wrappingColor") or "").strip().lower()
    wrapping_slug = re.sub(r"[^a-z0-9]+", "_", wrapping_raw).strip("_") or "default"
    size_raw = str(item.get("size") or "medium").strip().lower()
    size_val = (
        "small"
        if "small" in size_raw or "kecil" in size_raw
        else "large"
        if "large" in size_raw or "besar" in size_raw
        else "medium"
    )

    return {
        "id": pid,
        "name": name,
        "occasions": occasions,
        "price": effective_price,
        "color_palette": color_palette,
        "short_description": short_desc,
        "is_available": is_available,
        "tags": tags,
        "builder_preset": {
            "wrapping": wrapping_slug,
            "size": size_val,
        },
    }


def _fetch_products_from_backend() -> Optional[List[Dict[str, Any]]]:
    """Mengambil katalog produk aktif dari GET CATALOG_API_URL milik backend Express."""
    url = settings.CATALOG_API_URL
    if not url:
        return None

    try:
        response = httpx.get(
            url,
            headers={"Accept": "application/json"},
            timeout=settings.CATALOG_API_TIMEOUT_SECONDS,
        )
        if response.status_code != 200:
            logger.warning(
                "Endpoint katalog backend (%s) mengembalikan status non-200: %s",
                url,
                response.status_code,
            )
            return None

        payload = response.json()
        raw_items = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list) or len(raw_items) == 0:
            logger.warning(
                "Endpoint katalog backend (%s) mengembalikan daftar produk kosong atau tidak valid",
                url,
            )
            return None

        mapped: List[Dict[str, Any]] = []
        for raw in raw_items:
            converted = _map_backend_product(raw)
            if converted is not None:
                mapped.append(converted)

        if not mapped:
            logger.warning("Tidak ada item katalog valid yang dapat dipetakan dari %s", url)
            return None

        return _validate_products(mapped)
    except Exception as exc:
        logger.warning(
            "Gagal mengambil katalog produk dari %s (%s: %s)",
            url,
            type(exc).__name__,
            str(exc)[:150],
        )
        return None


def _load_fallback_local_products(products_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target_path = Path(products_path or settings.DUMMY_PRODUCTS_PATH)
    with target_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)
    return _validate_products(raw_data)


def load_products(
    products_path: Optional[Path] = None,
    force_reload: bool = False,
) -> List[Dict[str, Any]]:
    """Memuat katalog produk dengan prioritas backend API (cache TTL) dan graceful fallback lokal.

    Urutan resolusi:
    1. Jika `products_path` diberikan eksplisit -> baca file lokal tersebut langsung.
    2. Jika cache memori masih valid dalam jendela `CATALOG_CACHE_TTL_SECONDS` -> kembalikan cache.
    3. Fetch dinamis dari `GET CATALOG_API_URL` (Single Source of Truth backend Express).
    4. Jika fetch gagal dan cache sebelumnya tersedia -> pertahankan stale cache di memori.
    5. Jika gagal pada cold start (belum ada cache) -> fallback ke `data/dummy_products.json`.
    """
    global _products_cache, _catalog_fetched_at, _catalog_meta

    if products_path is not None:
        validated = _load_fallback_local_products(products_path)
        with _catalog_lock:
            _products_cache = validated
            _catalog_fetched_at = time.monotonic()
            _catalog_meta = {
                "catalog_count": len(validated),
                "unique_ids_valid": True,
                "catalog_source": "fallback_local",
            }
            return _products_cache

    now = time.monotonic()
    ttl = max(0, int(settings.CATALOG_CACHE_TTL_SECONDS))

    with _catalog_lock:
        if _products_cache is not None and not force_reload and (now - _catalog_fetched_at) < ttl:
            return _products_cache

    fetched = _fetch_products_from_backend()
    if fetched:
        with _catalog_lock:
            _products_cache = fetched
            _catalog_fetched_at = time.monotonic()
            _catalog_meta = {
                "catalog_count": len(fetched),
                "unique_ids_valid": True,
                "catalog_source": "backend_api",
            }
            return _products_cache

    with _catalog_lock:
        if _products_cache is not None:
            logger.warning(
                "Refresh katalog dari backend gagal; mempertahankan cache terakhir (%d produk)",
                len(_products_cache),
            )
            _catalog_fetched_at = time.monotonic()
            return _products_cache

    logger.warning(
        "Katalog backend tidak dapat dijangkau saat startup; menggunakan fallback lokal %s",
        settings.DUMMY_PRODUCTS_PATH,
    )
    fallback = _load_fallback_local_products()
    with _catalog_lock:
        _products_cache = fallback
        _catalog_fetched_at = time.monotonic()
        _catalog_meta = {
            "catalog_count": len(fallback),
            "unique_ids_valid": True,
            "catalog_source": "fallback_local",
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
