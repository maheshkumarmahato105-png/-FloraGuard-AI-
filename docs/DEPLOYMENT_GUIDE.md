# FloraGuard AI — Production Deployment Guide

**Architecture:** React 19 + Vite SPA (`frontend/`) + FastAPI + PyTorch `AgriVision-CNN` (`backend/app/`)

---

## 1. Environment Variables & Configuration

### Frontend (`frontend/.env` / Vercel / Build-Time)
- `VITE_API_BASE_URL`:
  - **Local development:** `http://127.0.0.1:8001`
  - **Split hosting (e.g., Vercel + Render/HF Spaces):** `https://<your-backend-domain>`
  - **Unified Docker / FastAPI SPA hosting:** `""` (empty string; uses same-origin relative `/api/v1/...` routes)
- `VITE_API_TIMEOUT_MS`: `30000` (or `60000` for cold-start cloud backends).

### Backend (`backend/.env` / Container Runtime)
- `APP_ENV`: `production`
- `INFERENCE_DEVICE`: `cpu` (cloud CPU containers) or `auto` / `cuda` (GPU hosts)
- `CORS_ORIGINS`: Comma-separated allowed frontend origins (e.g., `https://your-frontend.vercel.app`); wildcard `*` is rejected when `APP_ENV=production`.
- `MODEL_CHECKPOINT_PATH`: Default `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` (`11.04 MB` FP32).
- `DATABASE_URL`: Optional SQLAlchemy URL (defaults to `sqlite:///backend/runtime/plantdiseaseai.db`).
- `RETAIN_UPLOADED_IMAGES`: `false` (default privacy mode deletes temp uploads immediately after inference).
- `RATE_LIMIT_PER_MINUTE`: `60` (per-IP sliding window on `/api/v1/predict`).

---

## 2. Deployment Options

### Option A: Unified Docker Container (Recommended — Single Origin)
[`Dockerfile`](../Dockerfile) builds `frontend/dist` with `VITE_API_BASE_URL=""` using Node 20, installs CPU PyTorch wheels + backend requirements on Python 3.11-slim, copies `ml/configs`, `ml/src`, and `ml/experiments/checkpoints`, and runs FastAPI serving both the API (`/api/v1/*`) and SPA fallback (`/*`).

```bash
docker build -t floraguard-ai:latest .
docker run -p 8000:8000 -e APP_ENV=production -e INFERENCE_DEVICE=cpu floraguard-ai:latest
```
Verify health at `http://localhost:8000/api/v1/health`.

### Option B: Split Hosting (Vercel Frontend + Render / Hugging Face Spaces Backend)
1. **Frontend (Vercel):**
   - Root Directory: `frontend`
   - Build Command: `npm run build`
   - Output Directory: `dist`
   - [`frontend/vercel.json`](../frontend/vercel.json) provides SPA rewrite rules (`/(.*) -> /index.html`), immutable asset caching, and security headers.
   - Set `VITE_API_BASE_URL` to the deployed backend HTTPS URL.
2. **Backend (Render or Docker Space):**
   - [`render.yaml`](../render.yaml) installs CPU PyTorch wheels and runs:
     `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - Note: Ensure at least `1–2 GB` RAM for PyTorch + OpenCV + Grad-CAM; Hugging Face Spaces Docker (`16 GB` RAM) avoids Render Free `512 MB` memory limits.

---

## 3. CPU vs. GPU Assumptions
- **CPU Inference:** Measured `10.78 ms` forward-pass latency (`bs=1`, FP32). `ModelService` restricts `torch.set_num_threads(1)` on CPU and serializes inference via `threading.Lock()` for predictable memory usage.
- **GPU Inference (CUDA):** Measured `2.58 ms` forward-pass latency (`bs=1`, FP32 on RTX 5050 Laptop GPU). Set `INFERENCE_DEVICE=cuda` or `auto` on GPU-enabled hosts.

---

## 4. Pre-Deployment Verification Checklist
1. Confirm `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` SHA-256 matches `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`.
2. Run `cd frontend && npm test && npm run build`.
3. Run `pytest backend/app/tests -p no:cacheprovider -v`.
4. Verify `GET /api/v1/health` returns `{"status": "healthy", "model_ready": true}`.
5. Confirm no `.env` secrets or raw dataset files are committed (`git status`).
