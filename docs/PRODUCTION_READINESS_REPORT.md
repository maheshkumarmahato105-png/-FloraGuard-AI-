# FloraGuard AI — Production Readiness Report (Phase 6)

**Date:** 2026-12-08  
**Project:** FloraGuard AI / PlantDiseaseAI  
**Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (Verified unchanged)

---

## 1. Readiness Assessment Matrix

| Area | Status | Evidence & Details |
| :--- | :--- | :--- |
| **Model Integrity** | **Ready** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` untouched; SHA-256 verified before and after all changes. |
| **Frontend Build & Tests** | **Ready** | `vitest run`: `9/9` files, `41/41` tests passing. `vite build`: clean production bundle (`dist/`). |
| **Backend API & Security** | **Ready** | `pytest backend/app/tests`: `14/14` passing. Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`), path-traversal blocking on `/api/v1/explanations/{filename}`, magic-byte MIME/size validation (`400`/`413`/`415`), sanitized error handlers, per-IP rate limiting (`429`), and strict CORS production guard verified. |
| **ML Pipeline Integrity** | **Ready** | `pytest ml/tests`: `37/37` passing. |
| **Real Checkpoint E2E API** | **Ready** | Verified via `TestClient` with `best_model.pth` on CUDA: accepted predictions (`tomato_early_blight.png`, `healthy_leaf.png`), uncertainty rejection (`corn_rust.png`, `potato_late_blight.png`), `poor_image_quality`, `non_plant`, `415`/`400` invalid uploads, SPA route fallback, and SQLite history CRUD. |
| **Live Browser Viewport & Console QA** | **Blocked (Tooling)** | Chrome DevTools remote debugging (`DevToolsActivePort`) was unavailable and Playwright is not installed, so live rendered pixel/DOM checks at `360px`–`1920px` and physical webcam capture remain unverified in a live browser binary. |

---

## 2. Known Limitations & Remaining Blockers

1. **Lab-to-Field Domain Gap (Model Limitation):**
   - `AgriVision-CNN` achieved `99.53%` accuracy on PlantVillage held-out test images, but `9.24%` accuracy on uncontrolled external `PlantDoc` field photos. It is suitable for screening decision support, not standalone clinical agricultural diagnosis.
2. **Live Browser / Physical Camera E2E Pending:**
   - Enable Chrome remote debugging (`chrome://inspect/#remote-debugging`) or install Playwright (`npm --prefix frontend install -D @playwright/test`) to run visual viewport checks across `360px`, `390px`, `768px`, `1024px`, `1440px`, and `1920px` and live webcam capture tests.
3. **Production Deployment Memory Footprint:**
   - Free-tier hosting with `512 MB` RAM (such as Render Free) can hit out-of-memory pressure with PyTorch + OpenCV; Docker / Hugging Face Spaces (`16 GB` RAM) or `>= 2 GB` RAM instances are recommended for stable CPU PyTorch inference.
4. **SQLite Concurrency:**
   - Default SQLite persistence (`backend/runtime/plantdiseaseai.db`) works well for single-instance deployments (`--workers 1` or `--workers 2` with low write concurrency). High-concurrency multi-replica deployments should configure PostgreSQL via `DATABASE_URL`.
