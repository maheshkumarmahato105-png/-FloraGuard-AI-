"""Artifact storage abstraction supporting local disk (dev) and S3/Cloudflare R2 (prod)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any, Dict, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from ..core.config import Settings
from ..core.exceptions import BackendError

logger = logging.getLogger("plantdiseaseai.backend")

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png$")


class StorageUnavailableError(BackendError):
    """Raised when object storage is configured but temporarily unreachable."""

    def __init__(self, message: str = "Artifact object storage is temporarily unavailable.") -> None:
        super().__init__(message=message, status_code=503, error_code="storage_unavailable")


@dataclass(frozen=True)
class StoredArtifact:
    backend: str
    filename: str
    object_key: str


def sanitize_artifact_filename(filename: str) -> Optional[str]:
    """Validate strict PNG artifact filename (blocks slashes, .., null bytes)."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        return None
    if not _SAFE_FILENAME_RE.match(filename):
        return None
    return filename


def _normalize_prefix(prefix: str) -> str:
    clean = str(prefix or "").strip().lstrip("/")
    if not clean:
        return "floraguard/results/"
    return clean if clean.endswith("/") else f"{clean}/"


class ArtifactStorageService:
    """Unified private artifact storage service with local dev and S3/R2 backends."""

    def __init__(self, settings: Settings, s3_client: Any = None) -> None:
        self.settings = settings
        self.backend_mode = settings.resolved_storage_backend  # "local" | "s3"
        self.prefix = _normalize_prefix(settings.object_storage_prefix)
        self.bucket = settings.object_storage_bucket
        self.endpoint = settings.object_storage_endpoint
        self.region = settings.object_storage_region
        self._s3 = s3_client

        if self.backend_mode == "s3" and self._s3 is None:
            missing = [
                name
                for name, val in (
                    ("OBJECT_STORAGE_BUCKET", self.bucket),
                    ("OBJECT_STORAGE_ACCESS_KEY_ID", settings.object_storage_access_key_id),
                    ("OBJECT_STORAGE_SECRET_ACCESS_KEY", settings.object_storage_secret_access_key),
                )
                if not val
            ]
            if missing:
                logger.warning(
                    "S3/R2 storage selected but missing environment variables: %s",
                    ", ".join(missing),
                )
            else:
                client_kwargs: Dict[str, Any] = {
                    "aws_access_key_id": settings.object_storage_access_key_id,
                    "aws_secret_access_key": settings.object_storage_secret_access_key,
                    "region_name": self.region or "auto",
                    "config": BotoConfig(
                        signature_version="s3v4",
                        connect_timeout=5,
                        read_timeout=10,
                        retries={"max_attempts": 2},
                    ),
                }
                if self.endpoint:
                    client_kwargs["endpoint_url"] = self.endpoint
                self._s3 = boto3.client("s3", **client_kwargs)

    @property
    def active_backend(self) -> str:
        return self.backend_mode

    @property
    def is_s3_ready(self) -> bool:
        return self.backend_mode == "s3" and self._s3 is not None and bool(self.bucket)

    def build_object_key(self, filename: str) -> str:
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            raise ValueError("Invalid artifact filename for object storage.")
        return f"{self.prefix}{safe}"

    def resolve_local_path(self, filename: str) -> Optional[Path]:
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            return None
        root = self.settings.results_dir.resolve()
        candidate = (root / safe).resolve()
        if candidate.parent != root or not candidate.is_file():
            return None
        return candidate

    def put_png(self, filename: str, png_bytes: bytes) -> StoredArtifact:
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            raise ValueError("Invalid artifact filename.")

        if self.backend_mode == "s3":
            if not self.is_s3_ready:
                raise StorageUnavailableError("S3/R2 object storage is not initialized.")
            key = self.build_object_key(safe)
            try:
                # Explicitly upload without public ACL (private object storage by default)
                self._s3.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=png_bytes,
                    ContentType="image/png",
                )
                return StoredArtifact(backend="s3", filename=safe, object_key=key)
            except (BotoCoreError, ClientError, OSError) as exc:
                raise StorageUnavailableError("Failed to upload artifact to object storage.") from exc

        self.settings.results_dir.mkdir(parents=True, exist_ok=True)
        dest = (self.settings.results_dir.resolve() / safe)
        dest.write_bytes(png_bytes)
        return StoredArtifact(backend="local", filename=safe, object_key=safe)

    def get_png(self, filename: str, object_key: Optional[str] = None) -> Optional[bytes]:
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            return None

        if self.backend_mode == "s3":
            if not self.is_s3_ready:
                raise StorageUnavailableError("S3/R2 object storage is not initialized.")
            key = object_key if (object_key and ".." not in object_key and not object_key.startswith("/")) else self.build_object_key(safe)
            try:
                obj = self._s3.get_object(Bucket=self.bucket, Key=key)
                body = obj["Body"]
                return body.read() if hasattr(body, "read") else bytes(body)
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in ("NoSuchKey", "404", "NotFound"):
                    return None
                raise StorageUnavailableError("Object storage read failed.") from exc
            except (BotoCoreError, OSError) as exc:
                raise StorageUnavailableError("Object storage is unreachable.") from exc

        local_path = self.resolve_local_path(safe)
        if local_path is None:
            return None
        return local_path.read_bytes()

    def generate_signed_url(
        self, filename: str, object_key: Optional[str] = None, expires_seconds: int = 300
    ) -> Optional[str]:
        if self.backend_mode != "s3" or not self.is_s3_ready:
            return None
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            return None
        key = object_key if (object_key and ".." not in object_key) else self.build_object_key(safe)
        try:
            return str(
                self._s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": key},
                    ExpiresIn=max(60, min(int(expires_seconds), 3600)),
                )
            )
        except (BotoCoreError, ClientError):
            return None

    def delete_artifact(self, filename: str, object_key: Optional[str] = None) -> None:
        safe = sanitize_artifact_filename(filename)
        if safe is None:
            return
        if self.backend_mode == "s3" and self.is_s3_ready:
            key = object_key if (object_key and ".." not in object_key) else self.build_object_key(safe)
            try:
                self._s3.delete_object(Bucket=self.bucket, Key=key)
            except (BotoCoreError, ClientError, OSError):
                pass
            return

        local_path = self.resolve_local_path(safe)
        if local_path is not None:
            try:
                local_path.unlink()
            except OSError:
                pass

    def check_health(self) -> Dict[str, Any]:
        """Lightweight readiness check without exposing secrets, keys, or endpoints."""
        if self.backend_mode == "local":
            is_ephemeral_prod = self.settings.app_env.lower() == "production"
            return {
                "storage_backend": "local",
                "storage_ready": True,
                "storage_status": "local_ephemeral" if is_ephemeral_prod else "local",
                "persistent": not is_ephemeral_prod,
            }

        if not self.is_s3_ready:
            return {
                "storage_backend": "s3",
                "storage_ready": False,
                "storage_status": "s3_misconfigured",
                "persistent": False,
            }

        try:
            self._s3.head_bucket(Bucket=self.bucket)
            return {
                "storage_backend": "s3",
                "storage_ready": True,
                "storage_status": "s3_ready",
                "persistent": True,
            }
        except (BotoCoreError, ClientError, OSError):
            return {
                "storage_backend": "s3",
                "storage_ready": False,
                "storage_status": "s3_unavailable",
                "persistent": False,
            }
