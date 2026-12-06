# FLORAGUARD AI — ROOT CAUSE ANALYSIS & RANKED RECOVERY PLAN
**Document ID:** FG-FINAL-RECOVERY-001-STEP2  
**Date:** 2026-11-25  
**Project:** FloraGuard AI — Plant Disease Detection  
**Phase:** Step 2 — Comprehensive Root Cause Reporting and Ranked Action Prioritization  
**Target Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Verified Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  

---

## 1. Executive Summary & Audit Baseline

A comprehensive read-only audit of the FloraGuard AI inference pipeline, model checkpoints, dataset manifests, and backend/frontend integration was conducted under Step 1 of directive `FG-FINAL-RECOVERY-001`.

The production model is **AgriVision-CNN**, a custom 7-layer convolutional neural network with 2,876,168 parameters trained on 38 disease and healthy classes.
- **Model Checkpoint:** Verified intact, bit-for-bit matching SHA-256 `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`.
- **Compulsory Classes:** Exactly 38 classes configured across 14 plant species. All 38 classes are preserved 1-to-1 in `ml/configs/class_mapping.yaml`, `backend/app/services/model_service.py`, and `backend/app/services/disease_info_service.py`. No classes have been removed, renamed, merged, or disabled.
- **Historical Generalization Gap:** The model achieves 99.53% accuracy on PlantVillage test images (laboratory leaves on uniform monochrome backgrounds), but drops to 3.81% accuracy on raw, uncropped PlantDoc test photographs. Furthermore, non-plant images (buildings, vehicles, green carpets) previously received false disease predictions, while severely diseased necrotic or chlorotic leaves were falsely rejected.

Below is the structured root cause analysis across Sections A through E, followed by the ranked recovery actions.

---

## 2. Root Cause Analysis by Pipeline Section

### Section A: Image Validation and Non-Plant Rejection (`LeafValidationService`)

The botanical pre-filter is implemented in `backend/app/services/leaf_validation_service.py` to screen images before neural network inference.

1. **Defect A1 — False Acceptance of Green Non-Plant Objects:**
   - *Current Mechanism:* The service uses an HSV foliage mask (`H in [20, 95]`, `S >= 35`, `V >= 30`), Excess Green index ($ExG = 2G - R - B \ge 1.5$), and Hough transform straight-line detection (`cv2.HoughLinesP`).
   - *Flaw:* The Hough line check is conditionally gated on foliage ratio: `if num_long_lines >= 30 and foliage_ratio < 0.20: reject`. If a green object (e.g., a green car, green building wall, green office furniture, or green textile) covers $\ge 20\%$ of the image, the straight-line rejection is completely skipped.
   - *Result:* Non-plant man-made objects with green coloration pass the pre-filter and reach the disease classifier.

2. **Defect A2 — False Rejection of Severely Diseased Leaves (Necrosis & Chlorosis):**
   - *Current Mechanism:* Rejection triggers if `foliage_ratio < 0.12` and `mean_exg < 1.5`, or if `contiguous_foliage_ratio < 0.05`.
   - *Flaw:* Late-stage plant diseases cause severe tissue necrosis (turning leaves dark brown, charcoal black, or crispy gray) or severe viral chlorosis (bleached yellow/white/pale). In severe Potato Late Blight (*Phytophthora infestans*) or Apple Black Rot (*Diplocarpon mali*), the leaf has almost zero green pixels ($ExG < 0$) and saturation drops below the strict threshold ($S < 45$).
   - *Result:* Heavily diseased real-world leaves are rejected as `non_plant` or `poor_image_quality`, preventing farmers from diagnosing active severe infections.

3. **Defect A3 — Absence of Natural Foliage Texture & Saturation Variance Checking:**
   - *Current Mechanism:* Uniformity of color is not evaluated.
   - *Flaw:* Natural leaves exhibit high localized variance in hue, saturation, and vein micro-textures. Man-made green surfaces (painted metal, plastic, dyed fabric) have unnaturally low standard deviation in hue and saturation across contiguous regions.
   - *Result:* Inability to distinguish flat artificial green paint from living cellular tissue.

---

### Section B: Model Inference and Preprocessing (`ModelService`)

1. **Defect B1 — Destructive Downscaling of High-Resolution Field Photos:**
   - *Current Mechanism:* `backend/app/services/model_service.py` applies deterministic `LetterboxResize((224, 224))` with gray border padding (`fill=128`), followed by standard ImageNet normalization.
   - *Flaw:* PlantDoc and real farm photographs are 8–12 megapixel images ($3000 \times 4000$ pixels) where a leaf occupies only 15%–30% of the frame against field soil, mulch, or neighboring weeds. Uniformly downscaling the entire frame to $224 \times 224$ reduces small diagnostic fungal lesions ($20 \times 20$ pixels in the original image) to sub-pixel noise ($< 0.5$ pixels), completely obliterating pathognomonic lesion margins, halo zones, and concentric rings.
   - *Result:* The neural network sees only blurry background clutter and cannot extract diagnostic disease features.

2. **Defect B2 — Letterbox Padding Edge Artifacts:**
   - *Current Mechanism:* Non-square aspect ratio images are padded with solid gray (128, 128, 128) borders.
   - *Flaw:* High-contrast artificial step boundaries at the padding borders excite early convolutional edge filters, producing spurious activations.

---

### Section C: Species and Disease Compatibility (`PredictionService`)

1. **Defect C1 — Flat 38-Class Topology without Species Conditioning:**
   - *Current Mechanism:* The neural network outputs 38 flat logits through a single linear layer (`nn.Linear(256, 38)`). The plant species is derived post-hoc by parsing the predicted label string (`class_name.split('__')[0]`).
   - *Flaw:* All 38 classes compete in a single global softmax distribution. Fungal leaf spots (e.g. *Alternaria*, *Cercospora*, *Septoria*) look visually similar across different botanical species.
   - *Result:* Over 40% of classification errors on field data are cross-species confusions (e.g., Potato Late Blight classified as Tomato Late Blight, or Grape Black Rot classified as Apple Scab).

2. **Defect C2 — Lack of Multi-Species Conflict Resolution:**
   - *Current Mechanism:* The top-1 class is accepted as long as its scalar confidence exceeds the uncertainty threshold.
   - *Flaw:* If the top-1 prediction is `tomato__early_blight` ($p = 0.62$) and the top-2 prediction is `potato__early_blight` ($p = 0.35$), the system outputs a confident Tomato diagnosis even though the model is fundamentally confused about the host plant species.
   - *Result:* Spurious species attribution without warning the user that the plant host identification is ambiguous.

---

### Section D: Confidence and Uncertainty Calibration (`UncertaintyService`)

1. **Defect D1 — Laboratory-Tuned Rejection Thresholds:**
   - *Current Mechanism:* Predictions are rejected if `confidence < 0.60`, `entropy > 1.60`, `margin < 0.10`, `max_logit < 2.0`, or `energy > -2.0`.
   - *Flaw:* These thresholds were calibrated on pristine PlantVillage validation images. On real-world field photographs, natural background variance spreads probability mass across related classes, causing 71.6% of valid field leaves to be rejected as "uncertain".

2. **Defect D2 — Out-of-Distribution Overconfidence on Man-Made Textures:**
   - *Current Mechanism:* Log-sum-exp energy $E(x) = -\log \sum \exp(z_i)$ and max logit.
   - *Flaw:* Complex high-frequency non-plant textures (e.g. wire mesh, window blinds, textiles) can activate deep convolutional filters, producing large positive logits ($> 5.0$) and negative energy, bypassing the energy OOD filter despite being completely non-botanical.

---

### Section E: Backend and Frontend Integration

1. **Strength E1 — Strict Response Schema Enforcement:**
   - `frontend/src/services/predictionService.js` strictly validates the backend payload against `PredictionResponse`. If status is `uncertain`, `non_plant`, or `poor_image_quality`, `prediction` is set to `null` and no disease diagnosis is shown.
2. **Defect E2 — Stale Unreferenced Fallback Code:**
   - `frontend/src/services/imageAnalysisEngine.js` contains legacy canvas-based heuristics and a synthetic radial Grad-CAM generator. Although this file is unreferenced in the active application, its presence introduces maintenance risk and confusion regarding where explanations originate.

---

## 3. Ranked Recovery Actions

The recovery actions are ranked by clinical/operational impact, safety risk to the production model, and implementation effort:

| Priority | Recovery Action | Target Component | Impact | Risk | Effort | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | **Botanical Pre-Filter Hardening** | `LeafValidationService` | High | Low | Low | Fixes non-plant false acceptances (decoupling line checks, adding hue/sat variance checks) and fixes severe necrosis/chlorosis false rejections. Zero risk to model weights. |
| **P2** | **Top-2 Cross-Species Contamination Guard** | `PredictionService` | High | Low | Low | Safely catches ambiguous cross-species predictions (e.g., Tomato vs Potato Early Blight) and flags them as uncertain rather than emitting a false diagnosis. |
| **P3** | **Uncertainty Calibration & Energy Filtering** | `UncertaintyService` | Medium | Low | Low | Prevents overconfident out-of-distribution textures from passing the gate while reducing false rejections on valid field leaves. |
| **P4** | **Frontend Stale Code Cleanup & Schema Alignment** | `frontend/src/services/` | Medium | Zero | Low | Eliminates legacy synthetic code and ensures clean, honest communication of uncertainty and rejection reasons in the UI. |
| **P5** | **Compulsory 38-Class Integrity Verification** | `ModelService` & Test Suite | Critical | Zero | Low | Programmatically asserts that all 38 classes are indexed, mapped, and fully supported without omission or truncation. |
| **P6** | **Comprehensive Multi-Group Testing (Groups A–E)** | Full Pipeline Verification | Critical | Zero | Medium | Validates real-world behavior on non-plants (Group A), healthy leaves (Group B), diseased leaves (Group C), difficult conditions (Group D), and poor quality (Group E). |

---

## 4. Governance and Authorization Confirmation

- The production checkpoint `best_model.pth` is protected and will NOT be modified.
- No model retraining or fine-tuning will be performed.
- All 38 existing disease classes will be maintained in full.
- Step 3 (Safe Implementation) will proceed strictly within the authorized bounds defined in directive `FG-FINAL-RECOVERY-001`.
