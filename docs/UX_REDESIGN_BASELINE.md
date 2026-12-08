# FloraGuard AI — UX Redesign & Production Readiness Baseline (Phase 1)

**Date:** 2026-12-08  
**Active Project Directory:** `d:\MyFiles\Desktop\Plant Disease Detection`  
**Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Verified Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  

---

## 1. Executive Summary & Model Protection Baseline

Phase 1 consisted of a complete read-only inspection of the active project's frontend (`frontend/`), backend (`backend/app/`), ML configuration and evaluation reports (`ml/`), and deployment configuration (`Dockerfile`, `render.yaml`, `frontend/vercel.json`).

- **Production AI Model Integrity:** Verified `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` SHA-256 matches `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`. No model weights or ML training scripts will be modified.
- **Model Architecture:** `AgriVision-CNN` (2,871,350 parameters; 11.04 MB FP32; 38 canonical PlantVillage classes across 14 crop species; temperature scaling $T = 1.5622$).
- **Baseline Test Status (Observed):**
  - **Frontend (`vitest`):** `8/8` test files passed (`36/36` tests).
  - **Backend (`pytest backend/app/tests`):** `12/14` passed, `2` failed due to pre-existing code/test regressions documented in Section 5.

---

## 2. Current Routes & User-Facing Pages

| Route | Component | Purpose | Current Observations |
| :--- | :--- | :--- | :--- |
| `/` | `Dashboard.jsx` | Hero + Quick Scanner + Demo Presets + Telemetry Stats + Recent Scans + Quick Actions | Mixes landing hero, instant scanner, and internal telemetry; includes `"college-project grade"` phrasing; uses a 1.4s artificial `laserTimer` delay. |
| `/detection` | `Detection.jsx` | File upload / opt-in camera capture + Grad-CAM toggle + submit to `/api/v1/predict` | Functional core workflow (`ImageUploader`, `CameraCapture`, `ImagePreview`, `DetectionProgress`), uses generic card styling. |
| `/results/:requestId` | `Results.jsx` | Printable A4 diagnostic report displaying result, Grad-CAM, top-3, symptoms, treatment, telemetry | Hides `Navbar` and `MobileNavigation`; hardcodes fallback treatment/prevention/entropy strings; renders treatment grid even when leaf is Healthy; does not handle `unsupported_plant` explicitly. |
| `/history` | `History.jsx` | Paginated prediction history table/mobile cards with search, status filter, sort, and delete modal | Functional against `/api/v1/history`, but status filter only offers `all`, `success`, `uncertain` (missing `healthy`, `disease_detected`, `non_plant`, `poor_image_quality`). |
| `/settings` | `Settings.jsx` | Backend API URL override, health/model metadata display, Dark/Light theme selector | Functional; defaults theme to `dark`. |
| `/sample-report` | `SampleReport.jsx` | Static hardcoded sample report (`FLORA-DIAG-716808`) with fabricated `94.6%` / `Moderate` severity numbers | Hardcoded demo metrics and prominent CTA on homepage; conflicts with strict scientific integrity guidelines. |
| `*` | `NotFound.jsx` | 404 fallback page | Functional. |

**Missing User-Facing Experiences Required by Product Vision:**
- Dedicated **Landing Page** (`/`), **Disease Library** (38-class searchable/filterable catalog), **How It Works** walkthrough, and **Model Transparency** page/section with verified Phase 5 metrics and explicit lab-to-field limitations.

---

## 3. Current Component Structure

- **Layout:** `Sidebar.jsx` (forced `display: none !important` in `floraguard.css`), `Navbar.jsx` (top pill bar, hidden on `/results/*` and `/sample-report`), `MobileNavigation.jsx` (bottom fixed tab bar, hidden on `/results/*` and `/sample-report`), `PageContainer.jsx`.
- **Common:** `ConfirmModal.jsx`, `EmptyState.jsx`, `ErrorBoundary.jsx`, `ErrorMessage.jsx`, `FloraChatDrawer.jsx` (static keyword chatbot), `LoadingSpinner.jsx`, `StatusIndicator.jsx`, `ToastContainer.jsx`.
- **Dashboard:** `DashboardStats.jsx`, `QuickActions.jsx`, `RecentScans.jsx`.
- **Detection:** `ImageUploader.jsx`, `CameraCapture.jsx`, `ImagePreview.jsx`, `DetectionProgress.jsx`.
- **Results:** `GradCAMViewer.jsx`, `LocalizationViewer.jsx` (currently unused in `Results.jsx`), `PredictionCard.jsx` (unused in `Results.jsx`), `ConfidenceDisplay.jsx` (unused in `Results.jsx`), `DiseaseInformation.jsx` (unused in `Results.jsx`), `TopPredictions.jsx` (unused in `Results.jsx`).
- **Services & Hooks:** `api.js`, `predictionService.js`, `historyService.js`, `systemService.js`, `imageAnalysisEngine.js` (deprecated client-side canvas heuristic stub), `usePrediction.js`, `useBackendHealth.js`.
- **Data & Utils:** `data/diseases.js` (contains only 6 classes + risky fallback `lookupDisease()`), `utils/formatters.js`, `utils/validators.js`.

---

## 4. Verified Backend API Contracts (`backend/app/`)

1. **`GET /api/v1/health`** -> `HealthResponse` (`status`, `api_status`, `database_status`, `model_ready`, `model_status_detail`, `inference_device`, `app_version`).
2. **`GET /api/v1/system/info`** -> `SystemInfoResponse` (`app_name`, `app_version`, `model_name`, `num_classes`, `device_type`, `checkpoint_available`, `checkpoint_id`, `supported_image_formats`, `max_upload_size_bytes`, `explanation_available`, `explanation_method`, `explanation_disclaimer`, `image_retention_enabled`).
3. **`POST /api/v1/predict?generate_explanation={bool}`** (multipart `file`) -> `PredictionResponse`:
   - Valid accepted statuses: `"healthy"`, `"disease_detected"`, `"success"`.
   - Rejected/uncertain statuses: `"uncertain"`, `"non_plant"`, `"leaf_verification_unavailable"`, `"poor_image_quality"`, `"poor_quality"`, `"unsupported_plant"`, `"model_unavailable"`.
   - Payload fields: `request_id`, `status`, `message`, `prediction` (`class_name`, `display_name`, `plant_name`, `disease_name`, `confidence`, `top_predictions`, `is_healthy`), `uncertainty` (`entropy`, `margin`, `max_probability`, `is_uncertain`, `rejection_reasons`), `explanation` (`available`, `requested`, `method`, `heatmap_url`, `overlay_url`, `note`), `disease_information` (`disease_name`, `affected_plant`, `is_healthy`, `summary`, `symptoms`, `prevention`, `treatment`, `disclaimer`), `model_name`, `checkpoint_id`, `inference_device`, `created_at`.
   - HTTP error codes: `400` (`invalid_image`), `413` (`payload_too_large`), `415` (`unsupported_media_type`), `422` (`validation_error`), `429` (`rate_limit_exceeded`), `503` (`model_unavailable` / `database_unavailable`).
4. **`GET /api/v1/explanations/{filename}`** -> PNG file (`224x224`) or `404` (`not_found`).
5. **`GET /api/v1/history`** (`limit`, `offset`, `status`, `predicted_class`) -> `HistoryListResponse` (`total`, `limit`, `offset`, `items`).
6. **`GET /api/v1/history/{request_id}`** -> `HistoryRecordResponse`.
7. **`DELETE /api/v1/history/{request_id}`** -> `DeleteHistoryResponse` (`request_id`, `deleted`).

---

## 5. Identified Design Problems, Bugs & Functional Risks

### A. Visual & UX Problems
1. **Inconsistent Dark-Tech Aesthetic vs. Commercial AgTech Brand:** `index.html` and `ThemeContext.jsx` default to `data-theme="dark"` with neon emerald glows (`#34c759` on `#080b09`) and Apple-glass templates rather than a trustworthy, editorial botanical light palette (deep forest green, warm off-white, clean white surfaces, deep charcoal text).
2. **Unprofessional & Confusing Copy:** `Dashboard.jsx` advertises `"college-project grade, print-ready diagnostic report"` and showcases a static `FLORA-DIAG-716808` sample report with fabricated `94.6%` / `Moderate` severity numbers (`SampleReport.jsx`).
3. **Disconnected Information Architecture:** No dedicated **Disease Library** (all 38 classes) or **Model Transparency** page, and `Results.jsx` strips out `Navbar` and `MobileNavigation`, stranding users on mobile/desktop.
4. **Unused/Duplicated Components:** `PredictionCard.jsx`, `ConfidenceDisplay.jsx`, `DiseaseInformation.jsx`, `TopPredictions.jsx`, and `LocalizationViewer.jsx` exist in `components/results/` while `Results.jsx` re-implements inline report markup with hardcoded fallback strings (`'0.280'`, `'0.810'`, `"Apply protective copper fungicide..."`).
5. **Artificial Delays & Legacy Code:** `Dashboard.jsx` adds a fake 1.4s `laserTimer` around real inference; `imageAnalysisEngine.js` still contains unused synthetic Grad-CAM canvas code; `FloraChatDrawer.jsx` is a hardcoded keyword matcher disconnected from real analysis.

### B. Functional & Integration Bugs / Risks
1. **Backend History Status Mismatch (`backend/app/api/routes/history.py:75` & `backend/app/utils/response_builder.py:141`):**
   - `PredictionService` writes `status = "healthy"` or `"disease_detected"` to SQLite, while `history.py` and `response_builder.py` only attach `disease_information` when `record.status == "success"`. As a result, reopening any saved scan via `/api/v1/history/{request_id}` omits `disease_information` (causing `test_history_detail_includes_disease_info_for_success_and_null_for_uncertain` to fail).
   - Similarly, `frontend/src/services/historyService.js` (`fetchDashboardSummary`) queries `status=success`, missing `"healthy"` and `"disease_detected"` records.
   - `Results.jsx` (`normalizeHistoryRecord`) only treats `status === 'uncertain' || is_uncertain` as rejected, without explicitly preserving `non_plant`, `poor_image_quality`, `leaf_verification_unavailable`, or `unsupported_plant` messages on reopened history items.
2. **Healthy Leaf Showing Disease Treatment Fallback (`frontend/src/pages/Results.jsx:507-555`):**
   - When `isHealthy` is true or `diseaseInfo` lacks a second treatment item, `Results.jsx` renders `"3. Organic / Chemical Control: Apply protective copper fungicide..."`—inappropriate for healthy foliage.
3. **`Results.jsx` Hardcoded Fallback Telemetry (`line 586`):**
   - Falls back to `'0.280'` entropy and `'0.810'` margin if undefined instead of `'—'`.
4. **API Base URL Empty-String Bug (`frontend/src/services/api.js:14`):**
   - `if (raw && ...)` treats `VITE_API_BASE_URL=""` (used in `Dockerfile` for same-origin SPA hosting) as falsy and forces `https://floraguard-ai.onrender.com`. Checking `raw !== undefined` and using `''` when explicitly empty fixes Docker/same-origin deployment while preserving `frontend/.env` (`http://127.0.0.1:8001`) and `frontend/.env.production`.
5. **Disease Knowledge Base Coverage (`frontend/src/data/diseases.js`):**
   - Frontend catalog only covers 6 classes and `lookupDisease()` defaults unknown queries to `tomato_early_blight` (risk of misleading display). It must cover all **38 verified canonical classes** from `ml/configs/class_mapping.yaml` and `backend/app/services/disease_information_service.py` without false fallback matching.
6. **Pre-existing Test Fixture Failure (`backend/app/tests/test_phase9_integration.py:152`):**
   - `test_gradcam_concurrency_dimensions_cors_and_failure_resilience` passes a solid uniform `(45, 160, 55)` image which `LeafValidationService` rightly rejects as `poor_image_quality` (`lap_var == 0`, `std_lum == 0`), causing `body["explanation"]` to be `None`.

---

## 6. Proposed Redesign Architecture

1. **Design System (`docs/DESIGN_SYSTEM.md` & `src/styles/tokens.css`, `global.css`, `components.css`):**
   - Refined botanical palette with warm off-white canvas (`#F7F6F2`), clean white surfaces (`#FFFFFF`), deep forest green primary (`#1B4332`), fresh botanical green secondary (`#2D6A4F`), soft sage accent (`#D8E8DF` / `#52796F`), deep charcoal text (`#1A2420`), neutral grey muted text (`#5C6862`), and accessible semantic tones (success `#1E7A4C`, warning `#B45309`, error `#B91C1C`).
   - Clear typography (`Plus Jakarta Sans` / `Inter` + `Fraunces` or `Instrument Serif` / `Plus Jakarta Sans` editorial display + `JetBrains Mono` for telemetry), strict 4px/8px spacing rhythm, hairline borders, subtle elevation, and zero excessive gradients or glassmorphism.
   - Accessible light mode as the default signature experience, with optional dark theme toggle preserved for user preference in Settings.
2. **Information Architecture & Routes:**
   - `/` — **Home / Landing Page** (Hero with `"Healthy Plants Start With Early Detection."`, How It Works, Product Features, Supported Crops & Diseases preview, Model Transparency summary, FAQ, and Footer; primary CTA → `/detection`, secondary CTA → `/diseases`).
   - `/detection` — **Detect Disease** (Drag-and-drop / browse upload, opt-in live camera capture, clear photo guidelines, real upload & backend analysis progress, error/timeout/retry/cancel handling, optional Grad-CAM toggle).
   - `/results/:requestId` — **Prediction Results** (Full navigation preserved; explicit handling for all 8 prediction/rejection states; strong visual hierarchy; uploaded leaf + real Grad-CAM viewer when available; confidence & entropy/margin telemetry without fabricated severity percentages; accurate symptoms, prevention, treatment, and next steps; print-ready option; Analyze Another Leaf CTA).
   - `/diseases` — **Disease Library** (Complete 38-class taxonomy across all 14 crops, live search, crop species filter, health/disease filter, clean cards + detail modal/drawer with verified symptoms, prevention, and treatment from the existing knowledge base, plus helpful empty state).
   - `/transparency` — **Model Transparency** (Verified `AgriVision-CNN` specs, 38 classes, PlantVillage dataset splits, PlantVillage test accuracy `99.53%` / Macro-F1 `99.39%`, real-world PlantDoc external accuracy `9.24%` and explicit lab-to-field domain gap disclosure, temperature scaling calibration, uncertainty rejection thresholds, and input requirements).
   - `/history` & `/settings` — Preserved and restyled seamlessly within the unified design system (plus `/sample-report` cleanly redirected or retained with transparent disclaimer if linked, without fake default homepage prominence).
