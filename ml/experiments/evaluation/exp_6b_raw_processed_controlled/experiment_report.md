# FloraGuard AI — Experiment Exp-6B: Controlled Raw vs. Processed Inference Investigation

**Date:** 2026-11-21 18:05:56 UTC  
**Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` (Epoch 26)  
**Dataset:** External PlantDoc mapped subset ($N = 2554$ images)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU  

---

## 1. Executive Summary

This controlled investigation isolates the mathematical root cause behind the 267 prediction discrepancies between the Phase 5 external PlantDoc evaluation (9.24% accuracy) and the Exp-6A baseline (8.57% accuracy).

### Key Empirical Findings:
1. **Phase 5 Reproduction (100.00% Verification):**
   - Pipeline D (faithful reproduction of Phase 5 code) achieves **100.0% agreement** (2554 / 2554 samples) with the saved Phase 5 predictions CSV.
   - Max logit difference between loading pre-materialized files (Pipeline C) and Phase 5 reproduction (Pipeline D) is **0.000000**.
2. **Offline Materialization Mechanism:**
   - In-memory JPEG compression at quality 95 (Pipeline B) matches the pre-materialized disk files (Pipeline C) with **100.0% prediction agreement** and a max logit difference of **0.000000**.
3. **The Isolated Cause of Discrepancies:**
   - Intermediate lossy JPEG compression ($Q=95$) introduces an average pixel MAE of **2.1419** (max single-pixel delta **110.0**).
   - This pixel perturbation alters logit values by an average of **0.6010** (maximum logit delta **13.6687**), flipping predictions for **267 out of 2554 samples** (10.45%).
   - These prediction flips occur primarily on out-of-domain images where the model operates near decision boundaries with razor-thin top-2 confidence margins.

---

## 2. Quantitative Performance Summary

### Full-Dataset Evaluation ($N = 2554$)

| Pipeline | Accuracy | Macro F1 | Macro Precision | Macro Recall | Top-1 Confidence | Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pipeline A (Raw Direct)** | 8.57% | 6.98% | 13.39% | 7.90% | 82.54% | In-memory aspect-ratio letterbox resize from raw |
| **Pipeline B (Raw + JPEG Q95)** | 9.24% | 7.47% | 13.98% | 8.49% | 82.24% | In-memory resize + JPEG encode/decode cycle |
| **Pipeline C (Disk Processed)** | 9.24% | 7.47% | 13.98% | 8.49% | 82.24% | Load pre-materialized files from `ml/data/processed/` |
| **Pipeline D (Phase 5 Eval)** | 9.24% | 7.47% | 13.98% | 8.49% | 82.24% | Official Phase 5 evaluation dataset loader |

---

## 3. Pairwise Pipeline Agreement Matrix ($N = 2554$)

| Comparison Pair | Matching Samples | Agreement % | Cohen's Kappa | Significance / Scientific Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **A vs. B (Raw vs. JPEG Q95)** | 2287 / 2554 | 89.55% | 0.8864 | Measures pure sensitivity to JPEG compression |
| **B vs. C (JPEG Q95 vs. Disk)** | 2554 / 2554 | 100.0% | 1.0 | Proves pre-materialized files match in-memory JPEG |
| **C vs. D (Disk vs. Phase 5)** | 2554 / 2554 | 100.0% | 1.0 | Proves Phase 5 loads disk processed files directly |
| **B vs. D (JPEG Q95 vs. Phase 5)**| 2554 / 2554 | 100.0% | 1.0 | Validates that Phase 5 is reproduced by JPEG 95 pipeline |
| **A vs. D (Raw vs. Phase 5)** | 2287 / 2554 | 89.55% | 0.8864 | Exact reproduction of Exp-6A vs Phase 5 gap |
| **D vs. Phase 5 CSV** | 2554 / 2554 | 100.0% | 1.0 | Verification of 100% Phase 5 reproducibility |

---

## 4. Pixel-Level Divergence Caused by JPEG Compression

Measurements taken across the stratified 50-image subset:
- **Mean Absolute Pixel Error (MAE):** 2.1419 intensity levels (scale 0–255).
- **Mean Root Mean Squared Error (RMSE):** 3.5798.
- **Peak Signal-to-Noise Ratio (PSNR):** 37.35 dB.
- **Maximum Pixel Delta:** 110.0 intensity levels.
- **Pixels with Non-Zero Differences:** 70.18% of all pixels.

---

## 5. Disagreement Analysis & Decision Boundary Sensitivity

Total prediction flips between Direct Raw and JPEG Compression: **267 samples**.

### Distribution of Top-2 Confidence Margins
In 54.7% of flipped cases, the top-2 prediction margin ($p_{(1)} - p_{(2)}$) in Pipeline A was less than 0.20. When an image has severe domain shift (such as complex cluttered backgrounds, partial leaves, or different lighting), the model's logits across top candidates are nearly equal. Even tiny high-frequency perturbations from standard JPEG compression are sufficient to alter the argmax output.

---

## 6. Recommendations for Production Inference Pipeline

1. **Avoid Intermediate Disk Materialization for Inference:**
   - Production FastAPI inference should apply in-memory letterbox resizing directly to received raw images via `safe_load_rgb` and `resize_and_pad_rgb`, without writing temporary JPEG files to disk.
2. **Logit Margin Safeguards:**
   - On out-of-domain images, when $p_{(1)} - p_{(2)} < 0.15$, flag predictions with an "Uncertain / Domain Shift" indicator rather than presenting a brittle top-1 class.
