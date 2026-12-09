# FloraGuard AI — Production Stabilization Report (`FG-PRODUCTION-STABILIZATION-001`)

**Date:** 2026-12-09  
**Workspace:** `D:\MyFiles\Desktop\Plant Disease Detection`  
**Base Commit:** `9fbb51d` (`feat(ml,app): complete Track A honest calibration/UI and Track B field adaptation`)  
**Status:** Local Stages 1–3 Implemented & Verified | Real Cloud DB/S3/Render Deployment Pending User Approval & External Credentials

---

## 1. Initial Repository & Git Status

- Repository started clean at commit `9fbb51da60a41e4ef67bfe266efd07e1f480d746` on branch `main`.
- Existing local SQLite database `backend/runtime/plantdiseaseai.db` (`114,688` bytes) contained `128` rows in `prediction_history` (left untouched).
- Active production checkpoint configuration: `ml/experiments/checkpoints/exp_b_field_adapted/best_model.pth`, `T = 0.947004`, Track B uncertainty & shift-invariant OOD thresholds (`high >= 0.80`, `moderate >= 0.45`, `min_margin = 0.10`, `ood_min_logit_gap_mean = 3.20`, `ood_max_entropy = 2.30`, `species_mismatch_max_prob = 0.70`).

## 2. Baseline Verification & Checkpoints Before Implementation

Saved separately in `docs/production/CHECKPOINT_BASELINE_AUDIT.md`:
- Startup module import time (`backend.app.main` baseline): `9,817.6 ms` with `torch`, `torchvision`, `cv2`, `numpy`, **`pandas`, `sklearn`, `matplotlib`**, `sqlalchemy`, and `fastapi` all loaded eagerly at startup.
- Local `.venv` Windows baseline RSS (`create_app` -> model loaded): `744.7 MB` -> `771.2 MB` (`773.6 MB` peak).
- `51/51` Python tests (`backend/app/tests` + `ml/tests`) and `42/42` Vitest tests passing at commit `9fbb51d`.

## 3. Protected Checkpoint Hash Verification (Before & After)

| Checkpoint | Path | Expected SHA-256 | Before SHA-256 | After SHA-256 | Size (Bytes) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Track A (Original)** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` | `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` | `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` | `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` | `11,574,168` | **MATCH (Unchanged)** |
| **Track B (Active Production)** | `ml/experiments/checkpoints/exp_b_field_adapted/best_model.pth` | `C30EAD5CCFB609D2C8B8787CF902E93613382C903133A88140EC9A73832275A2` | `C30EAD5CCFB609D2C8B8787CF902E93613382C903133A88140EC9A73832275A2` | `C30EAD5CCFB609D2C8B8787CF902E93613382C903133A88140EC9A73832275A2` | `11,573,592` | **MATCH (Unchanged)** |

## 4. Files Modified / Added and Rationale

### Stage 1 — Image Processing & Memory Stabilization
- `frontend/src/utils/imageOptimizer.js` *(new)*: Browser pre-upload optimizer resizing longest dimension to `<= 512 px` with EXIF orientation (`createImageBitmap(..., { imageOrientation: 'from-image' })`), PNG alpha preservation, JPEG `0.90` conversion for opaque oversized images, and corrupt/undersized rejection.
- `frontend/src/pages/Detection.jsx`: Displays `"Optimizing Image…"` status, retains original selected image preview where practical, submits the optimized file cleanly, and surfaces client decode/validation errors without automatic retry loops.
- `frontend/src/components/detection/ImagePreview.jsx`: Displays original dimensions + optimized upload dimensions/byte size badge.
- `frontend/src/__tests__/ImageOptimizer.test.js` *(new)*: 5 unit tests covering `<= 512px` passthrough, `4000×3000` resize (`512×384` JPEG `0.90`), transparent PNG preservation, minimum size rejection, and corrupt image rejection.
- `backend/app/core/config.py`: Added `max_image_pixels` (`40,000,000`) and `max_decode_dimension` (`768`), plus PostgreSQL URL normalization and S3/R2 configuration fields.
- `backend/app/utils/image_validation.py`: Eliminated duplicate `Image.open` `.verify()` + `cv2.imdecode`, enforced `MAX_IMAGE_PIXELS` bomb guard from header dimensions before loading pixels, applied `ImageOps.exif_transpose`, and thumbnailed uploads `> 768 px`.
- `backend/app/services/leaf_validation_service.py`: Downscaled PIL image to `<= 384 px` *before* NumPy conversion and switched Laplacian computation to `cv2.CV_32F`, removing full-resolution `RGB` and `CV_64F` allocations.
- `backend/app/services/model_service.py`: Switched inference to `torch.inference_mode()` and decoupled checkpoint verification from `ml/src/evaluation/evaluate.py`.
- `backend/app/services/explanation_service.py`: Cloned input tensor cleanly for backward pass (`inference_mode`-safe), deleted temporary graph tensors explicitly (`gc.collect(0)`), and routed PNG persistence through `ArtifactStorageService`.
- `backend/app/tests/test_stage1_memory.py` *(new)*: 8 tests covering `224×224`, `384×384`, `512×512`, `1024×1024` JPEG/PNG, `4000×3000` JPEG, transparent PNG, EXIF orientation, corrupt JPEG, oversized file, and pixel bomb rejection.

### Stage 2 — PostgreSQL & S3-Compatible Artifact Storage
- `backend/app/database/database.py`: Normalized `postgres://` and `postgresql://` -> `postgresql+psycopg://`, configured PostgreSQL pooling (`pool_size=5`, `max_overflow=5`, `pool_recycle=1800`, `pool_pre_ping=True`), preserved SQLite support, and added non-destructive additive column check for legacy SQLite tables.
- `backend/app/database/models.py`: Added nullable columns `storage_backend`, `heatmap_object_key`, `overlay_object_key` on `PredictionHistory`.
- `alembic.ini` & `backend/app/database/migrations/` *(new)*: Initial idempotent migration `0001_initial_schema.py` preserving existing tables/records.
- `backend/app/database/migrate_sqlite.py` *(new)*: Read-only SQLite source reader + transactional, idempotent migration script with count and JSON integrity verification.
- `backend/app/services/storage_service.py` *(new)*: `ArtifactStorageService` abstracting private Cloudflare R2 / S3 storage (`boto3` `s3v4`, sanitized keys, outage-tolerant `StorageUnavailableError`) and local disk fallback (`results_dir`).
- `backend/app/services/history_service.py`, `backend/app/api/routes/prediction.py`, `backend/app/api/routes/health.py`, `backend/app/api/routes/system.py`, `backend/app/schemas/common.py`: Persisted storage keys, streamed artifacts via `/api/v1/explanations/{filename}` regardless of backend (`local` or `s3`), and exposed safe `database_backend` / `storage_backend` / `storage_status` metadata.
- `backend/app/tests/test_stage2_persistence_storage.py` *(new)*: Tests for Postgres URL normalization, Alembic repeatability, SQLite migration idempotency, S3 private upload/retrieval/404/503 outage handling, and restart persistence.

### Stage 3 — Startup Isolation, CORS Middleware Ordering, UX Cleanup & Templates
- `ml/src/models/checkpoint_verifier.py` *(new)*, `ml/src/evaluation/evaluate.py`, `ml/src/preprocess.py`, `ml/src/evaluation/calibration.py`: Isolated `verify_trained_checkpoint` + `softmax_numpy` from `pandas`, `scikit-learn`, and `matplotlib`; deferred `pandas` & `matplotlib` imports cleanly into their offline functions.
- `backend/app/main.py` & `backend/app/core/exceptions.py`: Reordered `CORSMiddleware` **outside** `@app.middleware("http")` so `HTTP 429` includes CORS headers, and added validated origin CORS headers to `_handle_unexpected_error` (`HTTP 500`) without exposing secrets or allowing unapproved origins.
- `backend/app/requirements.txt`: Trimmed to production serving dependencies (`fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `python-dotenv`, `sqlalchemy`, `alembic`, `psycopg[binary]`, `boto3`, `opencv-python-headless`, `pillow`, `numpy`, `pyyaml`, `httpx`), removing offline training/plotting packages (`pandas`, `scikit-learn`, `matplotlib`, `pytest`).
- `render.yaml` & `backend/.env.example`: Documented PostgreSQL `DATABASE_URL`, `OBJECT_STORAGE_*` keys, bounded decode/upload limits, and single-worker startup (`--workers 1`).
- `frontend/src/pages/History.jsx`, `frontend/src/pages/Settings.jsx`, `frontend/src/pages/Home.jsx`, `frontend/src/pages/ModelTransparency.jsx`, `frontend/src/__tests__/HistoryAndSettings.test.jsx`: Updated history unavailable error title (`"Prediction history service unavailable"`), displayed `database_backend` & `storage_status`, removed `"Phase 7"` internal wording, removed stale `"logit energy"` phrasing on Home, and removed literal Markdown backticks around `72%–80%`.
- `backend/app/tests/test_stage3_cors_startup_health.py` *(new)*: Verifies cold startup excludes `pandas`/`sklearn`/`matplotlib` and verifies CORS headers on `OPTIONS`, `200`, `400`, `413`, `429`, and `500` responses plus unapproved origin rejection.

## 5. Before / After Memory & Startup Measurements (Windows `.venv`, CPU Mode)

*Note: Measured locally on Windows 11 using `.venv` (which includes CUDA PyTorch shared libraries); Linux CPU-only container RSS on Render cannot be inferred directly from Windows Working Set sizes.*

| Metric | Before Stabilization | After Stage 1 + Stage 3 | Delta |
| :--- | :---: | :---: | :---: |
| **Module Import Time (`backend.app.main`)** | `9,817.6 ms` | `7,137.9 ms` | **`-2,679.7 ms` (`-27.3%`)** |
| **Heavy Offline Libs Imported at Startup** | `['pandas', 'sklearn', 'matplotlib']` | **`[]` (None)** | Removed from runtime path |
| **Model-Loaded Process RSS / Peak RSS** | `771.2 MB` / `773.6 MB` | `655.2 MB` / `657.6 MB` | **`-116.0 MB`** |
| **`384×384` JPEG Python Heap Peak (`tracemalloc`)** | `6.2 MB` | `6.2 MB` | Bounded (`<= 384px` CV) |
| **`1024×1024` JPEG Python Heap Peak** | `20.6 MB` | `6.2 MB` | **`-14.4 MB` (`-70%`)** |
| **`1024×1024` PNG Python Heap Peak** | `20.6 MB` | `6.2 MB` | **`-14.4 MB` (`-70%`)** |
| **`4000×3000` Smartphone JPEG Python Heap Peak** | `229.3 MB` | `4.6 MB` | **`-224.7 MB` (`-98.0%`)** |
| **`4000×3000` Total CPU Time (with Grad-CAM)** | `985 ms` | `~265 ms` | **`~3.7× faster`** |

*Remaining Capacity Note:* Even after eliminating `-116 MB` idle baseline and `-98%` image buffer peaks, PyTorch CPU + FastAPI + Track B model + Grad-CAM backward graph in production still operates close to Render Free Tier's `512 MB` RAM ceiling under concurrent requests or heavy native allocator retention. Upgrading Render to at least a **Starter / Standard (>= 1–2 GB RAM)** paid tier alongside managed PostgreSQL + S3/R2 is still strongly recommended before high-traffic production launch.

## 6. Prediction Regression Comparison (Before vs After Stage 1–3)

Tested on `exp_b_field_adapted/best_model.pth` (`T = 0.947004`, Grad-CAM ON):

| Sample | Status (Before -> After) | Tier (Before -> After) | Top-1 Class (Before -> After) | Confidence Delta |
| :--- | :--- | :--- | :--- | :---: |
| `pv_tomato_healthy` | `healthy -> healthy` | `high -> high` | `tomato__healthy -> tomato__healthy` | `0.0000` |
| `pv_potato_late_blight` | `disease_detected -> disease_detected` | `high -> high` | `potato__late_blight -> potato__late_blight` | `0.0000` |
| `plantdoc_tomato_lb` | `disease_detected -> disease_detected` | `moderate -> moderate` | `tomato__late_blight -> tomato__late_blight` | `0.0000` |
| `unsupported_oak_leaf` | `uncertain -> uncertain` | `ood_unreliable -> ood_unreliable` | `soybean__healthy -> soybean__healthy` | `0.0000` |
| `corn_rust_low` | `uncertain -> uncertain` | `low -> low` | `corn__cercospora_gray_leaf_spot -> corn__cercospora_gray_leaf_spot` | `0.0004` |
| `non_plant_green_ui` | `non_plant -> non_plant` | `None -> None` | `None -> None` | `0.0000` |
| `poor_quality_blur_r8` | `poor_image_quality -> poor_image_quality` | `None -> None` | `None -> None` | `0.0000` |

## 7. PostgreSQL, Alembic & Data Preservation Verification

- **Alembic Repeatability:** Verified `alembic upgrade head` twice consecutively against a fresh SQLite DB (`0` errors, all columns present).
- **Real 128-Row SQLite Dry-Run Migration:** Ran `migrate_sqlite_records` from the untouched `backend/runtime/plantdiseaseai.db` (`128` rows) into an isolated temporary SQLite target twice:
  - Run 1: `source_count=128`, `inserted=128`, `skipped_existing=0`, `target_total_count=128`, `verified_json_request_ids=3/3`.
  - Run 2: `inserted=0`, `skipped_existing=128`, `target_total_count=128` (strictly idempotent).

## 8. Final Test Results

- **Python Backend + ML Pytest (`pytest backend/app/tests ml/tests -v`):** **`64 passed, 0 failed`** (`test_stage1_memory.py` `8`, `test_stage2_persistence_storage.py` `3`, `test_stage3_cors_startup_health.py` `2`, plus all `51` existing backend & ML tests).
- **Frontend Vitest (`npm --prefix frontend test`):** **`10 test files, 47 passed, 0 failed`** (`ImageOptimizer.test.js` `5`, plus all `42` existing UI/service/routing tests).
- **Production Frontend Build (`npm --prefix frontend run build`):** **`vite build` succeeded cleanly in `2.39s`**.

## 9. Security Review

- Private S3/R2 uploads omit public ACLs; `/api/v1/explanations/{filename}` streams PNGs safely after strict filename validation (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png$`), blocking `..`, `/`, `\`, and null bytes.
- Database connection strings, object storage endpoints, access keys, and bucket names are never exposed in `/health`, `/system/info`, or exception payloads.
- Global `500` handler and `429` rate-limiter return sanitized JSON with `request_id` and apply CORS only to explicit `CORS_ORIGINS` or `^https://.*\.vercel\.app$` (no wildcard `*`).
- Pre-decode pixel guard (`MAX_IMAGE_PIXELS=40,000,000`) blocks decompression bombs before pixel allocation.

## 10. Status Matrix (`IMPLEMENTED` vs `TESTED` vs `BLOCKED` vs `REQUIRES USER APPROVAL`)

### IMPLEMENTED
- Stage 1 browser `<= 512px` image optimizer + backend single-pass bounded decode + `<= 384px` `CV_32F` leaf validation + Grad-CAM tensor cleanup.
- Stage 2 PostgreSQL SQLAlchemy/Alembic schema + non-destructive SQLite migration utility + `ArtifactStorageService` for private S3/R2 and local fallback + history DB error/empty separation.
- Stage 3 startup decoupling (`pandas`/`sklearn`/`matplotlib` removed from serving path), CORS outer wrapping for `429`/`500`, health breakdown, frontend UX copy cleanup, and `render.yaml`/`.env.example` templates.

### TESTED LOCALLY
- All `64` Python backend & ML tests passed cleanly after final edits.
- All `47` frontend Vitest tests + `vite build` passed cleanly after final edits.
- Stage 1 CPU heap (`tracemalloc`), RSS, latency, and 7-image prediction parity measured directly.
- Stage 2 Alembic `upgrade head`, 128-row SQLite migration dry-run, S3/R2 outage/restart persistence (isolated in-memory `boto3` stub), and Stage 3 CORS/startup checks passed locally.

### TESTED WITH REAL CLOUD SERVICES
- **None modified or run post-stabilization** (external cloud PostgreSQL & R2/S3 credentials are not configured locally, and pushing/deploying to Render or Vercel is prohibited by Section 10).

### BLOCKED (Awaiting External Services / Credentials)
- Live managed PostgreSQL integration test (`DATABASE_URL` not yet provisioned).
- Live Cloudflare R2 / S3 upload & signed-URL integration test (`OBJECT_STORAGE_*` credentials not yet provisioned).
- Post-stabilization Render Linux container RAM / `1024×1024` browser upload re-test (requires user approval to push and deploy).

### REQUIRES USER APPROVAL
1. Review and approve git commit & push to GitHub (`origin/main`).
2. Provision external managed PostgreSQL + Cloudflare R2 (or S3) private bucket.
3. Configure Render Environment Variables (`DATABASE_URL`, `OBJECT_STORAGE_BACKEND=s3`, `OBJECT_STORAGE_ENDPOINT`, `OBJECT_STORAGE_BUCKET`, `OBJECT_STORAGE_REGION`, `OBJECT_STORAGE_ACCESS_KEY_ID`, `OBJECT_STORAGE_SECRET_ACCESS_KEY`, `OBJECT_STORAGE_PREFIX=floraguard/results/`), run `alembic upgrade head` against PostgreSQL (plus optional `python -m backend.app.database.migrate_sqlite --target <DATABASE_URL>` if migrating local SQLite rows), and optionally upgrade Render plan RAM (`>= 1–2 GB`).
4. Trigger Render & Vercel production redeploys and rerun live browser QA.

## 11. Manual Deployment & Migration Runbook (After Approval)

```powershell
# 1. Run Alembic migrations against your PostgreSQL database:
$env:DATABASE_URL="postgresql+psycopg://<USER>:<PASS>@<HOST>:5432/<DB>"
alembic upgrade head

# 2. (Optional) Migrate existing local 128 SQLite rows idempotently:
python -m backend.app.database.migrate_sqlite --source backend/runtime/plantdiseaseai.db --target $env:DATABASE_URL
```

Configure on Render:
- `DATABASE_URL` = Managed PostgreSQL connection string
- `OBJECT_STORAGE_BACKEND` = `s3` (or `auto`)
- `OBJECT_STORAGE_ENDPOINT` = S3/R2 endpoint URL (e.g., `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`)
- `OBJECT_STORAGE_BUCKET` = Private bucket name
- `OBJECT_STORAGE_REGION` = `auto` (for R2) or AWS region
- `OBJECT_STORAGE_ACCESS_KEY_ID` = S3/R2 access key ID
- `OBJECT_STORAGE_SECRET_ACCESS_KEY` = S3/R2 secret key
- `OBJECT_STORAGE_PREFIX` = `floraguard/results/`

## 12. Rollback Instructions

- Application code rollback: `git checkout 9fbb51d -- <paths>` or revert the stabilization commit before deploying.
- Database rollback: Keep PostgreSQL data intact (non-destructive policy); set `OBJECT_STORAGE_BACKEND=local` if temporarily reverting artifact storage, or re-point Render to the previous commit without dropping `prediction_history`.
