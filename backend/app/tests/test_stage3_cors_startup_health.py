"""Stage 3 startup isolation, CORS across status codes, rate limit, and health tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings
from backend.app.main import create_app


def _make_settings(tmp_path: Path, rate_limit: int = 60, max_bytes: int = 10_000_000) -> Settings:
    return Settings(
        database_url=f"sqlite:///{(tmp_path / 'stage3.db').as_posix()}",
        model_checkpoint_path=tmp_path / "missing.pth",
        results_dir=tmp_path / "res",
        temp_upload_dir=tmp_path / "tmp",
        retained_uploads_dir=tmp_path / "up",
        inference_device="cpu",
        rate_limit_per_minute=rate_limit,
        max_upload_size_bytes=max_bytes,
    )


def test_backend_startup_imports_exclude_heavy_offline_libraries():
    """Verify cold import of backend.app.main does not load pandas, sklearn, or matplotlib."""
    code = (
        "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'ml/src'); "
        "import backend.app.main; "
        "loaded = [m for m in ('pandas', 'sklearn', 'matplotlib') if m in sys.modules]; "
        "print('HEAVY_LOADED:', loaded); "
        "assert not loaded, f'Unexpected heavy imports at startup: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_cors_headers_on_200_400_413_429_500_and_options_and_reject_unapproved(tmp_path: Path):
    """Verify CORSMiddleware wraps rate-limit (429) and error responses without exposing secrets."""
    app = create_app(settings=_make_settings(tmp_path, rate_limit=2, max_bytes=1200))
    vercel_origin = "https://flora-guard-ai-eight.vercel.app"
    preview_origin = "https://floraguard-git-feature-demo.vercel.app"
    evil_origin = "https://untrusted.example"

    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.model_service.is_ready = True
        app.state.model_service.checkpoint_id = "mock-stage3"

        # 1. Preflight OPTIONS
        opt = client.options(
            "/api/v1/predict",
            headers={
                "Origin": vercel_origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") == vercel_origin

        # 2. Preview origin HTTP 200
        h2 = client.get("/api/v1/health", headers={"Origin": preview_origin})
        assert h2.status_code == 200
        assert h2.headers.get("access-control-allow-origin") == preview_origin
        body_h = h2.json()
        assert body_h["database_backend"] == "sqlite"
        assert body_h["storage_backend"] == "local"
        assert body_h["storage_ready"] is True

        # 3. Unapproved origin blocked
        bad_cors = client.get("/api/v1/health", headers={"Origin": evil_origin})
        assert bad_cors.status_code == 200
        assert bad_cors.headers.get("access-control-allow-origin") is None

        # 4. Corrupt image -> HTTP 400 with CORS
        r400 = client.post(
            "/api/v1/predict",
            headers={"Origin": vercel_origin},
            files={"file": ("bad.jpg", b"\xff\xd8\xff\xe0broken", "image/jpeg")},
        )
        assert r400.status_code == 400
        assert r400.headers.get("access-control-allow-origin") == vercel_origin

        # 5. Oversized image -> HTTP 413 with CORS
        r413 = client.post(
            "/api/v1/predict",
            headers={"Origin": vercel_origin},
            files={"file": ("big.jpg", b"\xff\xd8\xff" + b"\x00" * 1500, "image/jpeg")},
        )
        assert r413.status_code == 413
        assert r413.headers.get("access-control-allow-origin") == vercel_origin

        # 6. Rate-limit trigger (limit=2 per min; request #3) -> HTTP 429 MUST STILL HAVE CORS
        r429 = client.post(
            "/api/v1/predict",
            headers={"Origin": vercel_origin},
            files={"file": ("rl.jpg", b"\xff\xd8\xff\xe0broken", "image/jpeg")},
        )
        assert r429.status_code == 429
        assert r429.json()["error_code"] == "rate_limit_exceeded"
        assert r429.headers.get("access-control-allow-origin") == vercel_origin

        # 7. Simulated unexpected 500 -> sanitized JSON + CORS
        def _boom(*_a, **_kw):
            raise RuntimeError("secret_internal_token=abc123")

        app.state.history_service.list_history = _boom
        r500 = client.get("/api/v1/history", headers={"Origin": vercel_origin})
        assert r500.status_code == 500
        assert r500.headers.get("access-control-allow-origin") == vercel_origin
        assert "secret_internal_token" not in r500.text
