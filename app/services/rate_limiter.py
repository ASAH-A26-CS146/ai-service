"""Pembatasan percakapan publik tanpa login: IP rate limit (sliding window) & session turn limit ber-TTL."""

import math
import threading
import time
from collections import deque
from typing import Deque, Dict, Mapping, Optional, Tuple

from app.core.config import settings

_ONE_MINUTE = 60.0
_ONE_HOUR = 3600.0

_lock = threading.Lock()
# Menyimpan timestamp request per IP untuk /api/v1/chat (hingga 1 jam) dan /api/v1/selection (hingga 1 menit)
_chat_ip_hits: Dict[str, Deque[float]] = {}
_selection_ip_hits: Dict[str, Deque[float]] = {}
# Menyimpan counter giliran percakapan per sessionId: {session_id: (turn_count, last_seen_monotonic)}
_session_turns: Dict[str, Tuple[int, float]] = {}


def clear_rate_limiters() -> None:
    """Mengosongkan seluruh state rate limit dan session turn (berguna untuk pengujian otomatis)."""
    with _lock:
        _chat_ip_hits.clear()
        _selection_ip_hits.clear()
        _session_turns.clear()


def extract_client_ip(headers: Mapping[str, str], fallback_host: Optional[str] = None) -> str:
    """Mengambil IP klien asli dari X-Forwarded-For (di balik Nginx) dengan fallback X-Real-IP / client.host."""
    xff = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip

    x_real_ip = headers.get("x-real-ip") or headers.get("X-Real-IP")
    if x_real_ip and x_real_ip.strip():
        return x_real_ip.strip()

    return (fallback_host or "unknown").strip() or "unknown"


def _prune_deque(timestamps: Deque[float], cutoff: float) -> None:
    while timestamps and timestamps[0] <= cutoff:
        timestamps.popleft()


def check_chat_rate_limit(client_ip: str) -> Tuple[bool, int]:
    """Memeriksa rate limit per menit dan per jam untuk POST /api/v1/chat.

    Mengembalikan `(allowed, retry_after_seconds)`.
    """
    now = time.monotonic()
    per_minute = max(1, int(settings.CHAT_RATE_LIMIT_PER_MINUTE))
    per_hour = max(1, int(settings.CHAT_RATE_LIMIT_PER_HOUR))

    with _lock:
        hits = _chat_ip_hits.setdefault(client_ip, deque())
        _prune_deque(hits, now - _ONE_HOUR)

        # Hitung request dalam 1 menit terakhir
        minute_cutoff = now - _ONE_MINUTE
        recent_minute = [ts for ts in hits if ts > minute_cutoff]
        if len(recent_minute) >= per_minute:
            retry_after = max(1, math.ceil(_ONE_MINUTE - (now - recent_minute[0])))
            return False, retry_after

        # Hitung request dalam 1 jam terakhir
        if len(hits) >= per_hour:
            retry_after = max(1, math.ceil(_ONE_HOUR - (now - hits[0])))
            return False, retry_after

        hits.append(now)
        return True, 0


def check_selection_rate_limit(client_ip: str) -> Tuple[bool, int]:
    """Memeriksa rate limit per menit untuk POST /api/v1/selection.

    Mengembalikan `(allowed, retry_after_seconds)`.
    """
    now = time.monotonic()
    per_minute = max(1, int(settings.SELECTION_RATE_LIMIT_PER_MINUTE))

    with _lock:
        hits = _selection_ip_hits.setdefault(client_ip, deque())
        _prune_deque(hits, now - _ONE_MINUTE)

        if len(hits) >= per_minute:
            retry_after = max(1, math.ceil(_ONE_MINUTE - (now - hits[0])))
            return False, retry_after

        hits.append(now)
        return True, 0


def check_and_increment_session_turn(
    session_id: Optional[str] = None,
    client_turn_count: Optional[int] = None,
) -> Tuple[bool, int]:
    """Memeriksa apakah sesi telah melampaui MAX_CHAT_TURNS_PER_SESSION.

    - Mendukung pelacakan via `sessionId` (disimpan di memori dengan TTL `SESSION_TTL_SECONDS`)
      dan/atau `turnCount` yang dikirim klien.
    - Jika `prior_turns >= MAX_CHAT_TURNS_PER_SESSION`, mengembalikan `(False, prior_turns)`
      tanpa menambah counter.
    - Jika masih dalam batas, menaikkan counter untuk giliran saat ini dan mengembalikan `(True, new_turn)`.
    """
    now = time.monotonic()
    max_turns = max(1, int(settings.MAX_CHAT_TURNS_PER_SESSION))
    ttl = max(1, int(settings.SESSION_TTL_SECONDS))
    clean_sid = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None

    with _lock:
        # Bersihkan sesi yang sudah kedaluwarsa secara berkala
        expired = [sid for sid, (_, last_seen) in _session_turns.items() if (now - last_seen) >= ttl]
        for sid in expired:
            del _session_turns[sid]

        server_turns = 0
        if clean_sid and clean_sid in _session_turns:
            server_turns, _ = _session_turns[clean_sid]

        prior_turns = server_turns
        if isinstance(client_turn_count, int) and client_turn_count > prior_turns:
            prior_turns = client_turn_count

        if prior_turns >= max_turns:
            if clean_sid:
                _session_turns[clean_sid] = (prior_turns, now)
            return False, prior_turns

        next_turn = prior_turns + 1
        if clean_sid:
            _session_turns[clean_sid] = (next_turn, now)
        return True, next_turn
