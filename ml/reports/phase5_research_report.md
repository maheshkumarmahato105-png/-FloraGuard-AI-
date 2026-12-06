# PlantDiseaseAI — Phase 5 Research Evaluation Report

- **Generated At (UTC):** `2026-11-21T16:41:29.988833+00:00`
- **Evaluation Status:** **`PARTIAL (1/3 checkpoints evaluated)`**
- **Scientific Integrity Guarantee:** Zero metrics have been fabricated. Any model without a verified trained Phase 4 checkpoint is explicitly reported as missing.

---

## 1. Research Objective

Rigorously evaluate and compare three custom/baseline convolutional architectures (**Simple CNN**, **AgriVision-CNN**, and **ResNet18 from scratch**) for multi-species plant leaf disease classification across:
1. In-domain generalization on the untouched Phase 2 **PlantVillage** held-out test split.
2. Out-of-domain real-world field generalization on the separate **PlantDoc** external dataset.
3. Perturbation robustness under realistic camera and lighting degradations.
4. Confidence calibration via validation-fitted temperature scaling (ECE & Brier score).
5. Fine-grained error analysis and CPU/GPU hardware inference efficiency.

---

## 2. Dataset Information (Measured from Phase 2 Manifest)

- **Internal Training Split (PlantVillage):** `37,844` images *(used in Phase 4 training only)*
- **Internal Validation Split (PlantVillage):** `8,127` images *(used for model selection & temperature scaling only)*
- **Untouched Internal Test Split (PlantVillage):** `8,123` images across `38` verified canonical classes
- **External Real-World Evaluation Dataset (PlantDoc):** `2,554` total valid unique images
  - Verified mapped images: **`2,554`** (`100.0%`) across `28` mapped classes
  - Unmatched/excluded external images: **`0`**
  - Duplicate-group overlap with PlantVillage training split: **`0`** (Independent: **`True`**)

---

## 3. Models Evaluated & Checkpoint Integrity Verification

| Architecture | Expected Checkpoint Path | Exists | Valid Trained Checkpoint | Epoch | Status / Notes |
| :--- | :--- | :---: | :---: | ---: | :--- |
| `simple_cnn` | `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\checkpoints\exp_b_simple_cnn\best_model.pth` | No | **No** | — | Trained checkpoint file not found (Phase 4 training has not been executed for this model). |
| `agrivision_cnn` | `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\checkpoints\exp_a_agrivision_cnn\best_model.pth` | Yes | **Yes** | 26 | Verified trained checkpoint. |
| `resnet18_baseline` | `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\checkpoints\exp_c_resnet18_scratch\best_model.pth` | No | **No** | — | Trained checkpoint file not found (Phase 4 training has not been executed for this model). |

---

## 4. Experimental Methodology

- **Deterministic Evaluation:** `model.eval()`, `torch.no_grad()`, zero test-time random augmentation, identical `224×224` aspect-ratio-preserving letterbox RGB preprocessing and ImageNet normalization as Phase 2/4.
- **Leakage Isolation:** Test split is never used for training, hyperparameter tuning, or calibration fitting. Temperature scaling is fitted **exclusively on validation logits** via LBFGS NLL minimization.
- **External Validation Hygiene:** PlantDoc uses verified mappings from `ml/configs/class_mapping.yaml`, preserving original labels and never assuming field accuracy from lab images.
- **Non-Destructive Robustness Testing:** All 10 realistic image perturbations (brightness, contrast, Gaussian blur, Gaussian noise, JPEG Q=30, ±12° rotation, warm/cool lighting tint) are applied in memory only.

---

## 5. Evaluation Metrics (Internal Held-Out PlantVillage Test Set)

| Model | Accuracy | Top-3 Acc | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Cohen's Kappa | MCC | OvR ROC-AUC (Macro) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agrivision_cnn` | 99.53% | 99.95% | 99.45% | 99.34% | **99.39%** | 99.53% | 0.9951 | 0.9951 | 99.98% |

---

## 6. Confusion Matrices

- **`agrivision_cnn`:** Correct `8,085` / Misclassified `38` — Raw: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\charts\agrivision_cnn\confusion_matrix.png` | Normalized: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\charts\agrivision_cnn\normalized_confusion_matrix.png`

---

## 7. Model Comparison Table (Measured Hardware + Evaluation Metrics)

| Architecture | Total Params | Trainable Params | FP32 Size (MB) | CPU Latency bs=1 (ms) | GPU Latency bs=1 FP32 (ms) | GPU Throughput bs=16 FP16 (img/s) | Peak GPU VRAM bs=16 (MB) | Test Accuracy | Test Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple_cnn` | 398,662 | 398,662 | 1.52 | 6.19 | 0.57 | 4128.9 | 131.1 | *Pending Phase 4* | *Pending Phase 4* |
| `agrivision_cnn` | 2,871,350 | 2,871,350 | 11.04 | 10.78 | 2.58 | 2729.7 | 139.6 | 99.53% | 99.39% |
| `resnet18_baseline` | 11,196,006 | 11,196,006 | 42.75 | 13.16 | 3.29 | 2987.3 | 121.1 | *Pending Phase 4* | *Pending Phase 4* |

Comparison CSV: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\metrics\model_comparison.csv` | Efficiency Chart: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\charts\model_comparison_efficiency.png`

> **Selection Policy:** No single winner is declared based on accuracy alone; final deployment selection must weigh Macro-F1, external field generalization (PlantDoc), calibration error (ECE), robustness degradation, and latency/memory constraints.

---

## 8. External Validation Results (PlantDoc — Real-World Field Images)

| Model | Mapped PlantDoc Acc | Mapped PlantDoc Macro-F1 | Internal-to-External Acc Drop | Internal-to-External Macro-F1 Drop |
| :--- | ---: | ---: | ---: | ---: |
| `agrivision_cnn` | 9.24% | 7.47% | +90.29% | +91.93% |

---

## 9. Robustness Testing Results (In-Memory Perturbations)

### `agrivision_cnn` (Sampled Test Images: `100`, Original Files Modified: `False`)

| Perturbation | Accuracy | Macro-F1 | Acc Drop | Macro-F1 Drop |
| :--- | ---: | ---: | ---: | ---: |
| `brightness_dark_0.65` | 99.00% | 98.33% | +1.00% | +1.67% |
| `brightness_bright_1.35` | 99.00% | 99.38% | +1.00% | +0.62% |
| `contrast_low_0.65` | 100.00% | 100.00% | +0.00% | +0.00% |
| `contrast_high_1.35` | 98.00% | 97.71% | +2.00% | +2.29% |
| `mild_blur_r1.5` | 93.00% | 89.30% | +7.00% | +10.70% |
| `gaussian_noise_std14` | 97.00% | 98.20% | +3.00% | +1.80% |
| `jpeg_compression_q30` | 98.00% | 95.80% | +2.00% | +4.20% |
| `small_rotation_12deg` | 100.00% | 100.00% | +0.00% | +0.00% |
| `warm_sunlight_tint` | 72.00% | 65.62% | +28.00% | +34.38% |
| `cool_shade_tint` | 80.00% | 73.57% | +20.00% | +26.43% |


---

## 10. Confidence Calibration Results (Validation-Fitted Temperature Scaling)

| Model | Optimal Temp (Val-Fitted) | Test ECE Before | Test ECE After | Test Brier Before | Test Brier After |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `agrivision_cnn` | 1.5622 | 0.0020 | 0.0021 | 0.0070 | 0.0068 |

---

## 11. Error Analysis

- **`agrivision_cnn`:** Misclassified `38` / `8,123` (`0.47%`) | Low-confidence (<60%): `15` | CSV: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\predictions\agrivision_cnn_test_predictions.csv` | Gallery: `C:\Users\Mahesh Kumar Mahato\Desktop\Plant Disease Detection\ml\experiments\evaluation\charts\agrivision_cnn\misclassification_gallery.png`

---

## 12. Inference Benchmarks (Measured Real Hardware Performance)

Measured with warm-up runs and explicit `torch.cuda.synchronize()` barriers on `224 × 224 × 3` inputs:

| Architecture | Condition | Hardware | Precision | Batch Size | Mean (ms) | Median (ms) | P95 (ms) | Throughput (img/s) | Peak VRAM (MB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple_cnn` | `cpu_bs1_fp32` | Intel64 Family 6 Model 183 Stepping 1, GenuineIntel | `fp32` | 1 | 6.19 | 6.11 | 6.59 | 161.4 | — |
| `simple_cnn` | `gpu_bs1_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 1 | 0.57 | 0.56 | 0.66 | 1740.8 | 23.48 |
| `simple_cnn` | `gpu_bs16_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 16 | 5.98 | 5.96 | 6.05 | 2674.5 | 215.84 |
| `simple_cnn` | `gpu_bs16_fp16` | NVIDIA GeForce RTX 5050 Laptop GPU | `amp_fp16` | 16 | 3.88 | 3.85 | 3.96 | 4128.9 | 131.09 |
| `agrivision_cnn` | `cpu_bs1_fp32` | Intel64 Family 6 Model 183 Stepping 1, GenuineIntel | `fp32` | 1 | 10.78 | 10.65 | 11.97 | 92.8 | — |
| `agrivision_cnn` | `gpu_bs1_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 1 | 2.58 | 2.56 | 2.72 | 388.0 | 35.41 |
| `agrivision_cnn` | `gpu_bs16_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 16 | 9.35 | 9.35 | 9.43 | 1711.8 | 252.80 |
| `agrivision_cnn` | `gpu_bs16_fp16` | NVIDIA GeForce RTX 5050 Laptop GPU | `amp_fp16` | 16 | 5.86 | 5.85 | 5.92 | 2729.7 | 139.63 |
| `resnet18_baseline` | `cpu_bs1_fp32` | Intel64 Family 6 Model 183 Stepping 1, GenuineIntel | `fp32` | 1 | 13.16 | 12.75 | 14.76 | 76.0 | — |
| `resnet18_baseline` | `gpu_bs1_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 1 | 3.29 | 3.81 | 4.17 | 304.0 | 68.38 |
| `resnet18_baseline` | `gpu_bs16_fp32` | NVIDIA GeForce RTX 5050 Laptop GPU | `fp32` | 16 | 7.89 | 7.86 | 8.01 | 2028.6 | 169.80 |
| `resnet18_baseline` | `gpu_bs16_fp16` | NVIDIA GeForce RTX 5050 Laptop GPU | `amp_fp16` | 16 | 5.36 | 5.36 | 5.41 | 2987.3 | 121.09 |

---

## 13. Limitations

1. **Missing Phase 4 Trained Checkpoints (Current State):** Because Phase 4 halted before starting lengthy GPU training pending user approval, classification accuracy, F1, confusion matrices, calibration curves, and error galleries cannot be measured yet and are intentionally left unpopulated.
2. **Lab-to-Field Domain Gap:** PlantVillage test performance measures controlled studio-leaf recognition only and must NEVER be extrapolated as real-world field accuracy without PlantDoc external validation.
3. **Agricultural Diagnostic Disclaimer:** Model outputs are decision-support research metrics and cannot claim clinical or agricultural diagnostic reliability without multi-season field validation across diverse cultivars and geographies.
4. **External Class Coverage:** PlantDoc covers 28 of PlantVillage's 38 canonical classes; 10 PlantVillage classes lack external PlantDoc field samples.

---

## 14. Research Conclusions & Next Steps

- **Completed & Verified in Phase 5:** The complete, leakage-safe evaluation suite (metrics, confusion matrices, classification reports, validation-fitted temperature scaling, PlantDoc external validation, 10-perturbation robustness testing, error analysis, multi-model comparison, and real CPU/GPU inference benchmarks) is fully implemented and unit-tested.
- **Measured Hardware Trade-Offs:** Real CPU and RTX 5050 GPU benchmarks above quantify the exact latency, throughput, parameter, and VRAM trade-offs among `simple_cnn`, `agrivision_cnn`, and `resnet18_baseline`.
- **To Populate Full Trained Model Results:** Run Phase 4 training for Experiments A, B, and C, then re-execute:
  ```powershell
  python ml/src/evaluation/evaluate.py
  ```
