"""Suite pengujian otomatis untuk BloomCraft AI Service (FastAPI TestClient + mock)."""

from unittest.mock import MagicMock, patch
from urllib.parse import unquote

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services import catalog_service, cta_builder, rate_limiter


MOCK_SETTINGS_PAYLOAD = {
    "success": True,
    "message": "Pengaturan toko berhasil dimuat",
    "data": {
        "storeProfile": {
            "brandName": "Bloomcraft AI",
            "whatsappNumber": "6281234567890",
            "studioAddress": "Studio Bloomcraft, Jl. Margonda Raya No. 88, Depok",
            "operationalHours": "Senin - Minggu, 09.00 - 20.00 WIB",
        },
        "pricingRules": {
            "baseArrangementFee": 20000,
        },
        "aiAssistantConfig": {
            "welcomeMessage": "Halo! Ada momen spesial apa hari ini?",
        },
        "updatedAt": "2026-11-20T13:30:00.000Z",
    },
}


def _make_mock_httpx_response(status_code: int = 200, payload=None):
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = payload if payload is not None else MOCK_SETTINGS_PAYLOAD
    return resp


@pytest.fixture(autouse=True)
def reset_runtime_caches():
    """Pastikan cache nomor WhatsApp dan rate limiter bersih di setiap test."""
    cta_builder.clear_store_settings_cache()
    rate_limiter.clear_rate_limiters()
    yield
    cta_builder.clear_store_settings_cache()
    rate_limiter.clear_rate_limiters()


@pytest.fixture(scope="module")
def client():
    with patch(
        "app.services.catalog_service.httpx.get",
        return_value=_make_mock_httpx_response(200, MOCK_BACKEND_CATALOG_PAYLOAD),
    ):
        catalog_service.clear_catalog_cache()
        with TestClient(app) as test_client:
            yield test_client


def test_health_check(client):
    """1. GET /health mengembalikan 200 OK dan seluruh artefak startup termuat valid."""
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    assert body["status"] == "healthy"
    assert body["service"] == "BloomCraft AI"
    assert body["model_loaded"] is True
    assert body["prompt_loaded"] is True
    assert body["catalog_count"] > 0
    assert body["unique_ids_valid"] is True


def test_chat_initial_incomplete_slots(client):
    """2. POST /api/v1/chat tahap awal mengembalikan struktur data lengkap dengan rekomendasi kosong."""
    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": None,
        "warna": None,
        "jawaban": "Baik kak, untuk acara wisuda kira-kira budget yang disiapkan berapa ya?",
    }

    with patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result):
        response = client.post(
            "/api/v1/chat",
            json={"message": "Mau cari buket untuk wisuda kak", "slots": {}},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True

    data = body["data"]
    assert isinstance(data["replyText"], str) and len(data["replyText"]) > 0
    assert isinstance(data["suggestedFollowUps"], list)
    assert 1 <= len(data["suggestedFollowUps"]) <= 3
    assert data["recommendedProductIds"] == []
    assert data["nextAction"] == "tanya_anggaran"
    assert data["slots"]["acara"] == "wisuda"
    assert data["cta"]["whatsapp"]["enabled"] is False
    assert data["cta"]["whatsapp"]["prefilledUrl"] is None
    assert data["cta"]["canvasBuilder"]["enabled"] is False
    assert data["cta"]["canvasBuilder"]["label"] == "Kustomisasi di 2D Bouquet Builder"


def test_chat_complete_slots_recommendations_and_dynamic_whatsapp_cta(client):
    """3. POST /api/v1/chat saat semua slot lengkap menghasilkan rekomendasi valid & CTA dinamis."""
    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": 200000,
        "warna": "pastel",
        "jawaban": "Siap kak, ini rekomendasi buket warna pastel untuk wisuda.",
    }

    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result),
        patch(
            "app.services.cta_builder.httpx.get",
            return_value=_make_mock_httpx_response(200, MOCK_SETTINGS_PAYLOAD),
        ) as mock_get,
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Warnanya pastel aja kak",
                "slots": {"acara": "wisuda", "anggaran": 200000},
            },
        )
        # Panggilan kedua dalam masa TTL harus memakai cache tanpa memanggil httpx.get lagi
        second_response = client.post(
            "/api/v1/chat",
            json={
                "message": "Warnanya pastel aja kak",
                "slots": {"acara": "wisuda", "anggaran": 200000},
            },
        )

    assert response.status_code == 200
    assert second_response.status_code == 200
    assert mock_get.call_count == 1

    data = response.json()["data"]
    assert data["nextAction"] == "tampilkan_rekomendasi"
    assert data["slots"] == {"acara": "wisuda", "anggaran": 200000, "warna": "pastel"}

    rec_ids = data["recommendedProductIds"]
    assert isinstance(rec_ids, list)
    assert 1 <= len(rec_ids) <= 3
    assert len(set(rec_ids)) == len(rec_ids)

    wa_cta = data["cta"]["whatsapp"]
    assert wa_cta["enabled"] is True
    assert wa_cta["label"] == "Pesan Langsung via WhatsApp"
    assert wa_cta["prefilledUrl"].startswith("https://wa.me/6281234567890?text=")
    assert "wisuda" in unquote(wa_cta["prefilledUrl"]).lower()

    canvas_cta = data["cta"]["canvasBuilder"]
    assert canvas_cta["enabled"] is True
    assert canvas_cta["label"] == "Kustomisasi di 2D Bouquet Builder"
    assert canvas_cta["actionRoute"] == settings.CANVAS_BUILDER_ROUTE
    assert canvas_cta["initialConfig"] == {
        "occasion": "wisuda",
        "colorPalette": "pastel",
        "maxBudget": 200000,
        "baseProductId": rec_ids[0],
    }


def test_chat_settings_timeout_uses_env_fallback_and_normalizes_number(client, monkeypatch):
    """4a. Saat GET /api/v1/settings timeout, sistem memakai fallback WHATSAPP_FALLBACK_NUMBER (08 -> 628)."""
    monkeypatch.setattr(settings, "WHATSAPP_FALLBACK_NUMBER", "0819-8765-4321")

    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": 200000,
        "warna": "pastel",
        "jawaban": "Berikut rekomendasi untuk kamu.",
    }

    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result),
        patch(
            "app.services.cta_builder.httpx.get",
            side_effect=httpx.TimeoutException("Request timed out"),
        ),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Warna pastel ya",
                "slots": {"acara": "wisuda", "anggaran": 200000},
            },
        )

    assert response.status_code == 200
    wa_cta = response.json()["data"]["cta"]["whatsapp"]
    assert wa_cta["enabled"] is True
    assert wa_cta["prefilledUrl"].startswith("https://wa.me/6281987654321?text=")


def test_chat_settings_failure_without_any_fallback_returns_200_safely(client, monkeypatch):
    """4b. Saat settings gagal dan fallback .env kosong, endpoint tetap 200 OK dengan prefilledUrl null."""
    monkeypatch.setattr(settings, "WHATSAPP_FALLBACK_NUMBER", "")

    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": 200000,
        "warna": "pastel",
        "jawaban": "Berikut rekomendasi untuk kamu.",
    }

    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result),
        patch(
            "app.services.cta_builder.httpx.get",
            side_effect=httpx.ConnectError("Connection refused"),
        ),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Warna pastel ya",
                "slots": {"acara": "wisuda", "anggaran": 200000},
            },
        )

    assert response.status_code == 200
    wa_cta = response.json()["data"]["cta"]["whatsapp"]
    assert wa_cta["enabled"] is False
    assert wa_cta["prefilledUrl"] is None


def test_selection_endpoint_updates_slot_and_triggers_recommendation(client):
    """5. POST /api/v1/selection memperbarui slot melalui LLM (dengan fallback aman) dengan respons konsisten."""
    mock_selection_llm = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": 200000,
        "warna": None,
        "jawaban": "Oke kak, budget Rp 200.000 untuk wisuda sudah dicatat! Warna apa yang disukai?",
    }
    # Step 1: pilih anggaran (belum lengkap)
    with patch("app.services.orchestrator.pahami_pesan", return_value=mock_selection_llm):
        resp_budget = client.post(
            "/api/v1/selection",
            json={"field": "anggaran", "value": "200rb", "slots": {"acara": "wisuda"}},
        )
    assert resp_budget.status_code == 200
    data_budget = resp_budget.json()["data"]
    assert data_budget["slots"] == {"acara": "wisuda", "anggaran": 200000, "warna": None}
    assert data_budget["nextAction"] == "tanya_warna"
    assert data_budget["recommendedProductIds"] == []
    assert "Rp 200.000" in data_budget["replyText"]
    assert "warna" in data_budget["replyText"].lower()

    # Step 2: pilih warna (slot lengkap -> rekomendasi + CTA aktif)
    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_selection_llm),
        patch(
            "app.services.cta_builder.httpx.get",
            return_value=_make_mock_httpx_response(200, MOCK_SETTINGS_PAYLOAD),
        ),
    ):
        resp_color = client.post(
            "/api/v1/selection",
            json={
                "field": "warna",
                "value": "pastel",
                "slots": {"acara": "wisuda", "anggaran": 200000},
            },
        )

    assert resp_color.status_code == 200
    data_color = resp_color.json()["data"]
    assert data_color["nextAction"] == "tampilkan_rekomendasi"
    assert data_color["slots"] == {"acara": "wisuda", "anggaran": 200000, "warna": "pastel"}
    assert len(data_color["recommendedProductIds"]) >= 1
    assert data_color["cta"]["whatsapp"]["enabled"] is True
    assert data_color["cta"]["whatsapp"]["prefilledUrl"].startswith(
        "https://wa.me/6281234567890?text="
    )
    assert data_color["cta"]["canvasBuilder"]["enabled"] is True
    assert data_color["cta"]["canvasBuilder"]["label"] == "Kustomisasi di 2D Bouquet Builder"
    assert data_color["cta"]["canvasBuilder"]["initialConfig"]["baseProductId"] == (
        data_color["recommendedProductIds"][0]
    )


def test_chat_rejects_message_exceeding_max_length(client):
    """6a. Pesan melebihi MAX_MESSAGE_LENGTH (300 karakter) ditolak dengan HTTP 422."""
    long_message = "a" * (settings.MAX_MESSAGE_LENGTH + 1)
    response = client.post(
        "/api/v1/chat",
        json={"message": long_message, "slots": {}},
    )
    assert response.status_code == 422


def test_chat_turn_limit_returns_graceful_cta_without_calling_llm(client):
    """6b. Percakapan melampaui MAX_CHAT_TURNS_PER_SESSION (10 giliran) diarahkan ke CTA tanpa panggil Gemini."""
    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": None,
        "warna": None,
        "jawaban": "Baik kak, budgetnya berapa?",
    }

    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result) as mock_llm,
        patch(
            "app.services.cta_builder.httpx.get",
            return_value=_make_mock_httpx_response(200, MOCK_SETTINGS_PAYLOAD),
        ),
    ):
        # Uji langsung via turnCount == 10 (sudah mencapai batas 10 giliran)
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Masih mau tanya-tanya lagi kak",
                "slots": {"acara": "wisuda"},
                "sessionId": "sess-limit-test",
                "turnCount": settings.MAX_CHAT_TURNS_PER_SESSION,
            },
        )

    assert response.status_code == 200
    mock_llm.assert_not_called()

    data = response.json()["data"]
    assert str(settings.MAX_CHAT_TURNS_PER_SESSION) in data["replyText"]
    assert data["recommendedProductIds"] == []
    assert data["cta"]["whatsapp"]["enabled"] is True
    assert data["cta"]["whatsapp"]["prefilledUrl"].startswith("https://wa.me/6281234567890?text=")
    assert data["cta"]["canvasBuilder"]["enabled"] is True
    assert data["cta"]["canvasBuilder"]["initialConfig"]["occasion"] == "wisuda"


def test_chat_rate_limit_returns_429_with_retry_after(client):
    """6c. Request beruntun melebihi CHAT_RATE_LIMIT_PER_MINUTE (15 req/menit) mengembalikan HTTP 429."""
    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": "wisuda",
        "anggaran": None,
        "warna": None,
        "jawaban": "Baik kak, untuk wisuda budgetnya berapa?",
    }
    headers = {"X-Forwarded-For": "203.0.113.42"}

    with patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result):
        for idx in range(settings.CHAT_RATE_LIMIT_PER_MINUTE):
            resp = client.post(
                "/api/v1/chat",
                json={"message": f"Halo pesan ke-{idx + 1}", "slots": {}},
                headers=headers,
            )
            assert resp.status_code == 200

        # Request ke-16 dalam 1 menit harus ditolak dengan 429 Too Many Requests
        blocked = client.post(
            "/api/v1/chat",
            json={"message": "Pesan melebihi batas", "slots": {}},
            headers=headers,
        )

    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
    assert int(blocked.headers["Retry-After"]) >= 1
    body = blocked.json()
    assert body["success"] is False
    assert "whatsapp" in body["message"].lower()


MOCK_BACKEND_CATALOG_PAYLOAD = {
    "success": True,
    "message": "Daftar produk katalog berhasil dimuat",
    "data": [
        {
            "id": "cat-live-901",
            "name": "Pastel Dream Graduation Custom",
            "slug": "pastel-dream-graduation-custom",
            "shortDescription": "Buket wisuda pastel langsung dari database Express.",
            "description": "Rangkaian bunga segar pastel untuk wisuda.",
            "price": 220000,
            "discountPrice": 195000,
            "currency": "IDR",
            "category": "Wisuda",
            "occasion": ["Wisuda", "Ulang Tahun"],
            "tags": ["Pastel", "Best Seller"],
            "wrappingColor": "Soft Pink",
            "size": "Medium (45 cm)",
            "isActive": True,
        },
        {
            "id": "cat-live-902",
            "name": "Crimson Anniversary Deluxe",
            "slug": "crimson-anniversary-deluxe",
            "shortDescription": "Buket mawar merah romantis untuk anniversary.",
            "description": "Rangkaian mawar merah elegan.",
            "price": 320000,
            "discountPrice": None,
            "currency": "IDR",
            "category": "Romantis",
            "occasion": ["Anniversary", "Valentine"],
            "tags": ["Merah", "Elegan"],
            "wrappingColor": "Hitam Matte",
            "size": "Large",
            "isActive": True,
        },
    ],
}


def test_dynamic_catalog_fetches_from_backend_and_caches_within_ttl(client):
    """7a. Katalog dimuat dinamis dari GET CATALOG_API_URL, dipetakan valid, dan di-cache selama TTL."""
    catalog_service.clear_catalog_cache()

    with patch(
        "app.services.catalog_service.httpx.get",
        return_value=_make_mock_httpx_response(200, MOCK_BACKEND_CATALOG_PAYLOAD),
    ) as mock_get:
        first = catalog_service.load_products()
        second = catalog_service.load_products()

        assert mock_get.call_count == 1
        assert len(first) == 2
        assert first == second
        assert first[0]["id"] == "cat-live-901"
        assert first[0]["price"] == 195000  # memakai discountPrice efektif
        assert "wisuda" in first[0]["occasions"]
        assert "pastel" in first[0]["color_palette"]

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["catalog_source"] == "backend_api"
        assert health_body["catalog_count"] == 2

        # Rekomendasi harus mengembalikan ID asli dari katalog backend Express
        with (
            patch(
                "app.services.orchestrator.pahami_pesan",
                return_value={"intent": "pilih_buket", "jawaban": "Siap kak!"},
            ),
            patch(
                "app.services.cta_builder.httpx.get",
                return_value=_make_mock_httpx_response(200, MOCK_SETTINGS_PAYLOAD),
            ),
        ):
            sel_resp = client.post(
                "/api/v1/selection",
                json={
                    "field": "warna",
                    "value": "pastel",
                    "slots": {"acara": "wisuda", "anggaran": 200000},
                },
            )
        assert sel_resp.status_code == 200
        assert sel_resp.json()["data"]["recommendedProductIds"][0] == "cat-live-901"


def test_chat_budget_only_does_not_prematurely_redirect_to_whatsapp(client):
    """8. Pesan hanya berisi budget tidak langsung dialihkan ke WhatsApp, melainkan lanjut tanya acara."""
    mock_llm_result = {
        "intent": "pilih_buket",
        "acara": None,
        "anggaran": 200000,
        "warna": None,
        "jawaban": "Baik, saya catat anggaran di bawah 200 ribu rupiah untuk buketnya.",
    }

    with patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result):
        response = client.post(
            "/api/v1/chat",
            json={"message": "Buket dengan budget di bawah Rp200.000", "slots": {}},
        )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["nextAction"] == "tanya_acara"
    assert data["cta"]["whatsapp"]["enabled"] is False
    assert "?" in data["replyText"]


def test_followup_operational_question_after_complete_slots_uses_llm_answer(client):
    """9. Pertanyaan lanjutan seperti 'Berapa lama proses pembuatannya?' memakai jawaban asli Gemini."""
    mock_llm_result = {
        "intent": "tanya_operasional",
        "acara": None,
        "anggaran": None,
        "warna": None,
        "jawaban": "Proses pembuatan buket biasanya memakan waktu sekitar 1-2 jam tergantung tingkat kerumitan rangkaian.",
    }

    with (
        patch("app.services.orchestrator.pahami_pesan", return_value=mock_llm_result),
        patch(
            "app.services.cta_builder.httpx.get",
            return_value=_make_mock_httpx_response(200, MOCK_SETTINGS_PAYLOAD),
        ),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Berapa lama proses pembuatannya?",
                "slots": {"acara": "valentine", "anggaran": 200000, "warna": "bebas"},
            },
        )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["nextAction"] == "arahkan_ke_whatsapp"
    assert "1-2 jam" in data["replyText"]
    assert data["recommendedProductIds"] == []
    assert data["cta"]["whatsapp"]["enabled"] is True


def test_dynamic_catalog_fallback_on_cold_start_and_stale_cache_on_refresh_error(
    client, monkeypatch
):
    """7b. Saat cold start gagal kembalikan [] tanpa crash, dan pertahankan stale cache saat refresh gagal."""
    # 1. Cold start backend down -> mengembalikan [] aman tanpa crash (tidak ada dummy JSON lokal)
    catalog_service.clear_catalog_cache()
    with patch(
        "app.services.catalog_service.httpx.get",
        side_effect=httpx.TimeoutException("Backend timeout"),
    ):
        empty_items = catalog_service.load_products()
        meta = catalog_service.get_catalog_status()
        assert empty_items == []
        assert meta["catalog_source"] == "unavailable"
        assert meta["catalog_count"] == 0

    # 2. Berhasil load dari backend -> TTL expired -> refresh gagal -> tetap pertahankan stale cache backend
    catalog_service.clear_catalog_cache()
    monkeypatch.setattr(settings, "CATALOG_CACHE_TTL_SECONDS", 0)
    with patch(
        "app.services.catalog_service.httpx.get",
        return_value=_make_mock_httpx_response(200, MOCK_BACKEND_CATALOG_PAYLOAD),
    ):
        loaded = catalog_service.load_products()
        assert loaded[0]["id"] == "cat-live-901"

    with patch(
        "app.services.catalog_service.httpx.get",
        side_effect=httpx.ConnectError("Backend sementara mati"),
    ):
        stale = catalog_service.load_products()
        assert stale[0]["id"] == "cat-live-901"
        assert catalog_service.get_catalog_status()["catalog_source"] == "backend_api"

    # Kembalikan cache bersih ke katalog mock backend
    catalog_service.clear_catalog_cache()
    with patch(
        "app.services.catalog_service.httpx.get",
        return_value=_make_mock_httpx_response(200, MOCK_BACKEND_CATALOG_PAYLOAD),
    ):
        catalog_service.load_products(force_reload=True)

