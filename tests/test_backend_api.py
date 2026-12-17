"""Integration tests for FastAPI backend endpoints, validation, and uncertainty handling."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


def _make_png_bytes(width: int = 128, height: int = 128, color=(70, 140, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_model_info():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["num_classes"] == 28

        r_info = client.get("/api/model-info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["num_classes"] == 28
        assert len(info["classes"]) == 28


def test_frontend_served_at_root():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "AgroGuard" in r.text


def test_predict_valid_image_and_abstention_behavior():
    img_bytes = _make_png_bytes(224, 224)
    with TestClient(app) as client:
        # Force abstention with high confidence threshold
        r_abstain = client.post(
            "/api/predict?confidence_threshold=0.99&include_gradcam=true",
            files={"file": ("leaf.png", img_bytes, "image/png")},
        )
        assert r_abstain.status_code == 200
        d1 = r_abstain.json()
        assert len(d1["top_3"]) == 3
        assert d1["uncertainty"]["abstained"] is True
        assert d1["uncertainty"]["status"] == "uncertain"
        assert d1["prediction"] is None
        assert d1["gradcam"]["overlay_data_url"].startswith("data:image/png;base64,")

        # Allow confident prediction with low threshold
        r_conf = client.post(
            "/api/predict?confidence_threshold=0.0&entropy_threshold=1.0&include_gradcam=false",
            files={"file": ("leaf.png", img_bytes, "image/png")},
        )
        assert r_conf.status_code == 200
        d2 = r_conf.json()
        assert d2["uncertainty"]["abstained"] is False
        assert d2["prediction"] is not None
        assert d2["gradcam"]["enabled"] is False


def test_predict_validation_errors():
    with TestClient(app) as client:
        # Empty file
        r_empty = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert r_empty.status_code == 400
        assert r_empty.json()["error"] == "EMPTY_FILE"

        # Non-image payload
        r_bad = client.post(
            "/api/predict",
            files={"file": ("not_img.txt", b"hello world", "text/plain")},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"] == "CORRUPT_IMAGE"

        # Too small image
        tiny = _make_png_bytes(16, 16)
        r_tiny = client.post(
            "/api/predict",
            files={"file": ("tiny.png", tiny, "image/png")},
        )
        assert r_tiny.status_code == 400
        assert r_tiny.json()["error"] == "IMAGE_TOO_SMALL"
