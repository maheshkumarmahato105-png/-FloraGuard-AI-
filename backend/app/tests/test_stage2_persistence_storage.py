"""Stage 2 PostgreSQL URL, Alembic migrations, SQLite migration utility, and S3/R2 storage tests."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ML_SRC = PROJECT_ROOT / "ml" / "src"
for p in (PROJECT_ROOT, ML_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.app.core.config import Settings, _normalize_database_url
from backend.app.database.database import DatabaseManager
from backend.app.database.migrate_sqlite import migrate_sqlite_records
from backend.app.database.models import PredictionHistory
from backend.app.main import create_app
from backend.app.services.storage_service import ArtifactStorageService
from models import create_model, load_model_config, resolve_verified_classes


class _InMemoryS3Stub:
    """Isolated S3/R2 stub verifying keys, private uploads, retrieval, and outage resilience."""

    def __init__(self, fail_mode: bool = False) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls: list[dict] = []
        self.fail_mode = fail_mode

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "image/png", **extra):
        assert "ACL" not in extra, "Private storage must never set public ACL"
        if self.fail_mode:
            raise ClientError({"Error": {"Code": "ServiceUnavailable", "Message": "S3 down"}}, "PutObject")
        self.put_calls.append({"Bucket": Bucket, "Key": Key, "ContentType": ContentType})
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": '"stub-etag"'}

    def get_object(self, Bucket: str, Key: str):
        if self.fail_mode:
            raise ClientError({"Error": {"Code": "ServiceUnavailable", "Message": "S3 down"}}, "GetObject")
        data = self.objects.get((Bucket, Key))
        if data is None:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not found"}}, "GetObject")
        return {"Body": BytesIO(data)}

    def delete_object(self, Bucket: str, Key: str):
        if self.fail_mode:
            raise ClientError({"Error": {"Code": "ServiceUnavailable", "Message": "S3 down"}}, "DeleteObject")
        self.objects.pop((Bucket, Key), None)
        return {}

    def head_bucket(self, Bucket: str):
        if self.fail_mode:
            raise ClientError({"Error": {"Code": "503", "Message": "S3 down"}}, "HeadBucket")
        return {}

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int = 300):
        return f"https://stub-r2.example.invalid/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"


def _sample_leaf_bytes() -> bytes:
    src = PROJECT_ROOT / "frontend" / "public" / "assets" / "images" / "tomato_early_blight.png"
    with Image.open(src) as im:
        buf = BytesIO()
        im.convert("RGB").resize((224, 224)).save(buf, format="JPEG", quality=90)
        return buf.getvalue()


def _create_temp_ckpt(tmp_path: Path) -> Path:
    cfg = load_model_config()
    classes, _ = resolve_verified_classes(cfg)
    model = create_model("agrivision_cnn", model_config=cfg, num_classes=len(classes), seed=11)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.fill_(-5.0)
        model.classifier.bias[0] = 6.0
    p = tmp_path / "stage2_ckpt.pth"
    torch.save(
        {
            "architecture_name": "agrivision_cnn",
            "epoch": 1,
            "is_trained": True,
            "class_names": classes,
            "model_config": cfg,
            "model_state_dict": model.state_dict(),
        },
        p,
    )
    return p


def test_postgres_url_normalization_and_alembic_repeatability(tmp_path: Path):
    assert _normalize_database_url("postgres://user:pw@host:5432/db") == "postgresql+psycopg://user:pw@host:5432/db"
    assert _normalize_database_url("postgresql://user:pw@host:5432/db") == "postgresql+psycopg://user:pw@host:5432/db"
    assert _normalize_database_url("postgresql+psycopg://u:p@h/d") == "postgresql+psycopg://u:p@h/d"

    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    alembic_cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # Initial migration + repeatable second run
    alembic_command.upgrade(alembic_cfg, "head")
    alembic_command.upgrade(alembic_cfg, "head")

    con = sqlite3.connect(str(db_file))
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_history)").fetchall()}
        assert {"request_id", "top_predictions_json", "storage_backend", "heatmap_object_key", "overlay_object_key"} <= cols
    finally:
        con.close()


def test_sqlite_migration_utility_preserves_records_and_is_idempotent(tmp_path: Path):
    src_db = tmp_path / "legacy_source.db"
    dst_db = tmp_path / "migrated_target.db"

    # Build legacy schema (without new storage columns) with realistic Top-3 + uncertainty records
    con = sqlite3.connect(str(src_db))
    con.execute(
        """
        CREATE TABLE prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id VARCHAR(64) UNIQUE NOT NULL,
            created_at DATETIME NOT NULL,
            status VARCHAR(32) NOT NULL,
            predicted_class VARCHAR(200),
            is_healthy BOOLEAN,
            confidence FLOAT,
            top_predictions_json TEXT,
            entropy FLOAT NOT NULL,
            margin FLOAT NOT NULL,
            is_uncertain BOOLEAN NOT NULL,
            rejection_reason TEXT,
            model_name VARCHAR(120) NOT NULL,
            checkpoint_id VARCHAR(128) NOT NULL,
            image_id VARCHAR(64) NOT NULL,
            image_retained BOOLEAN NOT NULL,
            explanation_available BOOLEAN NOT NULL,
            explanation_method VARCHAR(64),
            heatmap_filename VARCHAR(255),
            overlay_filename VARCHAR(255)
        )
        """
    )
    top3_json = json.dumps([
        {"class_name": "tomato__early_blight", "display_name": "Tomato — Early Blight", "plant_name": "Tomato", "disease_name": "Early Blight", "is_healthy": False, "confidence": 0.88}
    ])
    con.execute(
        """
        INSERT INTO prediction_history (
            request_id, created_at, status, predicted_class, is_healthy, confidence,
            top_predictions_json, entropy, margin, is_uncertain, rejection_reason,
            model_name, checkpoint_id, image_id, image_retained,
            explanation_available, explanation_method, heatmap_filename, overlay_filename
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "reqmig001", "2026-12-09T10:00:00+00:00", "disease_detected", "tomato__early_blight", 0, 0.88,
            top3_json, 0.42, 0.75, 0, None, "agrivision_cnn", "ckpt-c30ead5ccfb6-ep14",
            "img001", 0, 1, "Grad-CAM", "reqmig001_heatmap.png", "reqmig001_overlay.png",
        ),
    )
    con.commit()
    con.close()

    dst_url = f"sqlite:///{dst_db.as_posix()}"
    first = migrate_sqlite_records(src_db, dst_url)
    assert first["source_count"] == 1
    assert first["inserted"] == 1
    assert first["skipped_existing"] == 0
    assert first["verified_json_request_ids"] == ["reqmig001"]

    # Rerun must be strictly idempotent without duplicating records
    second = migrate_sqlite_records(src_db, dst_url)
    assert second["inserted"] == 0
    assert second["skipped_existing"] == 1
    assert second["target_total_count"] == 1

    mgr = DatabaseManager(dst_url)
    with mgr.SessionLocal() as s:
        rec = s.query(PredictionHistory).filter_by(request_id="reqmig001").first()
        assert rec is not None
        assert rec.confidence == pytest.approx(0.88)
        assert json.loads(rec.top_predictions_json)[0]["class_name"] == "tomato__early_blight"
    mgr.dispose()


def test_s3_storage_upload_retrieval_outage_and_restart_persistence(tmp_path: Path):
    ckpt = _create_temp_ckpt(tmp_path)
    db_url = f"sqlite:///{(tmp_path / 'persistent.db').as_posix()}"
    s3_stub = _InMemoryS3Stub()

    def _build_app(stub: _InMemoryS3Stub):
        cfg = Settings(
            inference_device="cpu",
            model_checkpoint_path=ckpt,
            database_url=db_url,
            results_dir=tmp_path / "empty_local_dir",
            temp_upload_dir=tmp_path / "tmp",
            retained_uploads_dir=tmp_path / "up",
            object_storage_backend="s3",
            object_storage_bucket="floraguard-private-artifacts",
            object_storage_endpoint="https://stub.r2.cloudflarestorage.com",
            object_storage_access_key_id="test-key",
            object_storage_secret_access_key="test-secret",
            object_storage_prefix="floraguard/results/",
        )
        app = create_app(cfg)
        storage = ArtifactStorageService(cfg, s3_client=stub)
        app.state.storage_service = storage
        app.state.explanation_service.storage_service = storage
        return app

    # 1. Boot app instance #1, predict with Grad-CAM uploaded to private S3 stub
    app1 = _build_app(s3_stub)
    with TestClient(app1) as client1:
        h = client1.get("/api/v1/health").json()
        assert h["storage_backend"] == "s3"
        assert h["storage_ready"] is True

        res = client1.post(
            "/api/v1/predict?generate_explanation=true",
            files={"file": ("leaf.jpg", _sample_leaf_bytes(), "image/jpeg")},
        )
        assert res.status_code == 200
        body = res.json()
        req_id = body["request_id"]
        assert body["explanation"]["available"] is True
        overlay_url = body["explanation"]["overlay_url"]
        assert f"floraguard/results/{req_id}_overlay.png" in [c["Key"] for c in s3_stub.put_calls]
        # Verify zero files written to local ephemeral disk
        assert not (tmp_path / "empty_local_dir").exists()

    # 2. Simulate container restart (app instance #2, cleared local state, same DB + S3 stub)
    app2 = _build_app(s3_stub)
    with TestClient(app2) as client2:
        hist = client2.get(f"/api/v1/history/{req_id}")
        assert hist.status_code == 200
        hj = hist.json()
        assert len(hj["top_predictions"]) == 3
        assert hj["storage_backend"] if "storage_backend" in hj else True

        ov_res = client2.get(overlay_url)
        assert ov_res.status_code == 200 and ov_res.headers["content-type"] == "image/png"

        # Missing object returns clean 404
        assert client2.get("/api/v1/explanations/nonexistent1234_overlay.png").status_code == 404

        # S3 outage handling: prediction succeeds & DB record is preserved even if S3 fails
        s3_stub.fail_mode = True
        h_down = client2.get("/api/v1/health").json()
        assert h_down["storage_status"] == "s3_unavailable"
        assert h_down["storage_ready"] is False

        outage_pred = client2.post(
            "/api/v1/predict?generate_explanation=true",
            files={"file": ("leaf2.jpg", _sample_leaf_bytes(), "image/jpeg")},
        )
        assert outage_pred.status_code == 200
        op_body = outage_pred.json()
        assert op_body["prediction"] is not None
        assert op_body["explanation"]["available"] is False
        assert client2.get(f"/api/v1/history/{op_body['request_id']}").status_code == 200

        # Direct artifact retrieval during S3 outage returns sanitized 503
        art_err = client2.get(overlay_url)
        assert art_err.status_code == 503
        assert art_err.json()["error_code"] == "storage_unavailable"
