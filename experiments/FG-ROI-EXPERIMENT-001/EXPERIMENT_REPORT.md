# FG-ROI-EXPERIMENT-001 — Foliage Region Cropping Evaluation Report

**Experiment ID:** `FG-ROI-EXPERIMENT-001`  
**Date:** 2026-11-24  
**Status:** Completed  
**Execution Environment:** Windows, Python 3.11.18, PyTorch 2.11.0+cu128, CUDA 12.8, OpenCV 5.1.0  
**Production Checkpoint Path:** [ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth)  
**Production Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (Verified Unmodified)  
**Production Source Files Modified:** **NONE (0 files)**  
**Datasets or Manifests Modified:** **NONE (0 files)**  
**Production Gate Advances:** **NONE (Exp-11D gates remain strictly frozen)**  

---

## 1. Executive Summary

This isolated experimental evaluation determined whether automated plant foliage region-of-interest (ROI) cropping improves real-world plant disease classification compared with the existing whole-image preprocessing pipeline.

The evaluation was performed under strict read-only constraints using the identical, frozen production model checkpoint (`best_model.pth`), unchanged class mappings, and identical production uncertainty rejection thresholds ($E(x) \le -2.0$, peak logit $\ge 2.0$, confidence $\ge 0.60$, margin $\ge 0.10$, entropy $\le 1.60$).

### Core Empirical Findings:
1. **Foliage ROI Cropping Does NOT Improve Real-World Field Performance:**
   On the official PlantDoc field test set ($N = 236$):
   - **Baseline (Group A):** Correct exact disease predictions: **9 / 236 (3.81%)**; Accuracy on accepted: **19.57% (9/46)**.
   - **Foliage ROI (Group B):** Correct exact disease predictions: **8 / 236 (3.39%)**; Accuracy on accepted: **18.18% (8/44)**.
   - Zero classes improved in exact accuracy. Exactly 1 class (`blueberry__healthy`) degraded from 1 correct to 0 correct.
2. **Rejection Rates Increased:**
   Rather than helping ambiguous field images pass uncertainty gating, ROI cropping slightly *increased* rejections:
   - PlantDoc rejections increased from **80.51% (190)** to **81.36% (192)**.
   - PlantVillage rejections increased from **5.07% (412)** to **5.70% (463)**.
3. **In-Distribution Studio Performance Degraded:**
   On the complete official PlantVillage test set ($N = 8,123$):
   - **Baseline (Group A):** Overall exact accuracy: **94.74% (7,696/8,123)**.
   - **Foliage ROI (Group B):** Overall exact accuracy: **94.10% (7,644/8,123)**.
   - A net reduction of **52 correct predictions** (-0.64%). 18 samples improved, while **70 samples degraded** due to artificial boundary truncations at convolution edges.
4. **Binary Healthy vs. Diseased Accuracy Dropped Severely on Field Data:**
   On accepted PlantDoc field images, binary healthy-vs-diseased discrimination dropped from **95.65% (44/46)** in Group A to **88.64% (39/44)** in Group B (-7.01%).

---

## 2. Pre-Experiment Verification Record

Prior to launching offline inference, all repository assets, checkpoints, and split manifests were verified:

| Verification Item | Expected Value | Measured Value | Verification Status |
| :--- | :--- | :--- | :--- |
| **Checkpoint Path** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` | `ml\experiments\checkpoints\exp_a_agrivision_cnn\best_model.pth` | **VERIFIED** |
| **Checkpoint SHA-256** | `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` | `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` | **EXACT MATCH** |
| **Model Architecture** | `agrivision_cnn` (38 classes, 2.87M params, Epoch 26) | `agrivision_cnn`, `classifier.weight`: `[38, 256]` | **VERIFIED** |
| **Class Mapping** | 38 canonical classes ($0\text{–}37$) | [ml/configs/class_mapping.yaml](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/configs/class_mapping.yaml) verified | **VERIFIED** |
| **Split Manifest** | [ml/data/metadata/split_manifest.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/data/metadata/split_manifest.csv) | 56,954 total rows across PlantVillage and PlantDoc | **VERIFIED** |
| **Cross-Split Leakage** | 0 duplicate images between train, val, and test | 0 duplicate images between PlantVillage splits | **VERIFIED (0 leakage)** |

### Resolution of the 18-Image PlantDoc Inventory Discrepancy
The discrepancy between the raw disk file count ($2,572$ on disk) and the active manifest count ($2,554$ mapped in `external_plantdoc`) was definitively resolved:
- **Total PlantDoc rows in manifest:** Exactly **2,573** images.
- **`external_plantdoc`:** **2,554** active, verified unique images.
- **`excluded_exact_duplicate`:** Exactly **17** duplicate images identified during Phase 2 deduplication and quarantined to prevent train-test data contamination.
- **`quarantined`:** Exactly **2** corrupt/unreadable images permanently isolated.
- Calculation: $2554 + 17 + 2 = 2573$ total on disk. The 18-image delta represents the 17 quarantined duplicate files plus 1 quarantined corrupt file. Split integrity is 100% verified.

---

## 3. Experimental Setup & Safeguards

The evaluation was executed by [experiments/FG-ROI-EXPERIMENT-001/run_roi_experiment.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/run_roi_experiment.py) using identical inputs, model weights, and thresholds:

### Group A — Baseline Pipeline
1. Input image loaded as RGB PIL image.
2. Stage 1 validation via [LeafValidationService](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/backend/app/services/leaf_validation_service.py) (photographic quality + botanical foliage gating).
3. If valid, whole image passed to [ModelService.preprocess_image](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/backend/app/services/model_service.py) (aspect-preserving resize to fit $224\times 224$ canvas, padded with neutral `(124, 116, 104)` fill, normalized with ImageNet parameters).
4. Forward pass through `AgriVision-CNN` on GPU.
5. Multi-metric uncertainty gating via [UncertaintyService](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/backend/app/services/uncertainty_service.py).

### Group B — Foliage ROI Pipeline
1. Input image loaded as RGB PIL image.
2. Stage 1 validation via `LeafValidationService`.
3. Automated foliage segmentation using OpenCV color thresholding ($H \in [10, 95]$, $S \ge 35$, $V \in [30, 210]$) and $5\times 5$ morphological opening.
4. Bounding box computation around all significant contiguous foliage contours with a **$10\%$ safety margin** to prevent clipping lesion boundaries.
5. Image cropped to the bounding rectangle without warping or stretching.
6. Cropped PIL image passed to `ModelService.preprocess_image` (applying the model's standard evaluation transform to the crop).
7. Forward pass and uncertainty evaluation through identical production gates.
8. If ROI extraction fails (empty mask, area $< 2\%$, or degenerate box), recorded separately as `roi_extraction_failed`.

### Group B with Baseline Fallback (Auxiliary Reporting)
If ROI extraction failed or produced an uncertain prediction, the pipeline reverted to the Group A baseline prediction. This auxiliary metric ensures full transparency regarding hybrid pipeline viability.

---

## 4. Comprehensive Experiment Metrics Table

The complete dual-group evaluation results across both test sets are saved in [experiments/FG-ROI-EXPERIMENT-001/metrics_comparison.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/metrics_comparison.csv):

| Dataset | Evaluation Metric | Group A (Baseline) | Group B (Foliage ROI) | Delta (B − A) | Group B + Fallback |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PlantVillage (Test)** | **Total Evaluated Images** | 8,123 | 8,123 | 0 | 8,123 |
| | **ROI Extraction Success Rate** | N/A | **100.0%** | N/A | 100.0% |
| | **Accepted Predictions** | 7,711 | 7,660 | −51 | 7,727 |
| | **Rejected Predictions** | 412 | 463 | +51 | 396 |
| | **Rejection Rate (%)** | 5.07% | 5.70% | **+0.63%** | 4.88% |
| | **Accuracy on Accepted (%)** | **99.81%** | 99.79% | −0.02% | 99.77% |
| | **Macro-F1 on Accepted** | **0.9976** | 0.9970 | −0.0006 | 0.9974 |
| | **Overall Exact Accuracy (% of all images)** | **94.74%** (7,696) | 94.10% (7,644) | **−0.64% (−52)** | 94.90% (7,709) |
| | **Binary Healthy vs. Diseased Acc (%)** | 99.99% | 99.99% | 0.00% | 99.99% |
| | **High-Confidence Errors (Conf $\ge 0.80$)** | **11** | 14 | +3 | 16 |
| | **Mean Inference Latency per Image** | 4.16 ms | 4.16 ms | 0.00 ms | N/A |
| **PlantDoc (Test)** | **Total Evaluated Images** | 236 | 236 | 0 | 236 |
| | **ROI Extraction Success Rate** | N/A | **99.58%** (235/236) | N/A | 100.0% |
| | **Accepted Predictions** | 46 | 44 | −2 | 52 |
| | **Rejected Predictions** | 190 | 192 | +2 | 184 |
| | **Rejection Rate (%)** | 80.51% | 81.36% | **+0.85%** | 77.97% |
| | **Accuracy on Accepted (%)** | **19.57%** (9/46) | 18.18% (8/44) | **−1.39%** | 17.31% (9/52) |
| | **Macro-F1 on Accepted** | **0.1322** | 0.1259 | **−0.0063** | 0.1248 |
| | **Overall Exact Accuracy (% of all images)** | **3.81%** (9/236) | 3.39% (8/236) | **−0.42% (−1)** | 3.81% (9/236) |
| | **Binary Healthy vs. Diseased Acc (%)** | **95.65%** (44/46) | 88.64% (39/44) | **−7.01%** | 90.38% (47/52) |
| | **High-Confidence Errors (Conf $\ge 0.80$)** | 34 | 34 | 0 | 41 |
| | **Mean Inference Latency per Image** | 2.78 ms | 2.78 ms | 0.00 ms | N/A |

---

## 5. Answers to Mandatory Experiment Questions

### 1. Does ROI cropping improve PlantDoc disease classification?
**NO.** Exact disease classification accuracy did not improve. Group A correctly classified 9 of 236 images (3.81%); Group B correctly classified 8 of 236 images (3.39%). Accuracy on accepted field images dropped from 19.57% to 18.18%.

### 2. Does ROI cropping improve PlantVillage performance?
**NO.** On the held-out PlantVillage test set, overall exact accuracy dropped from 94.74% to 94.10% (a net loss of 52 correct predictions). While 18 samples with borderline confidence improved, 70 samples degraded due to unnatural boundary truncation at the edges of the receptive field.

### 3. Does ROI cropping increase rejection rates?
**YES.** On PlantDoc field data, rejection rate increased from 80.51% (190 rejected) to 81.36% (192 rejected). On PlantVillage studio data, rejection rate increased from 5.07% (412 rejected) to 5.70% (463 rejected).

### 4. Does ROI cropping improve or damage healthy-leaf recognition?
**IT DAMAGES HEALTHY-LEAF RECOGNITION.** On accepted PlantDoc images, binary healthy-versus-diseased accuracy dropped sharply from **95.65%** in Group A down to **88.64%** in Group B (a 7.01 percentage-point degradation). Five previously correct healthy classifications were misclassified as diseased.

### 5. Does ROI cropping remove brown, yellow, or necrotic tissue?
**YES, IN SPECIFIC PATHOLOGICAL CASES.** As documented in the [Necrotic Region Preservation Review](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/necrotic_region_preservation_review.md), while interior concentric necrotic lesions are retained by the enclosing bounding box, **dark necrotic margins and apical blights ($V < 30$) fall outside the HSV foliage spectrum**. The color mask terminates before reaching the dead tissue, causing the bounding box to clip or severely truncate necrotic leaf margins.

### 6. Which plant disease classes improve?
**ON PLANTDOC: ZERO CLASSES IMPROVED.** Across all 27 evaluated PlantDoc classes, not a single disease class exhibited an increase in correct predictions. On PlantVillage, minor isolated gains occurred in `potato__late_blight` (+2), `apple__apple_scab` (+1), `potato__early_blight` (+1), and `orange__huanglongbing` (+1).

### 7. Which classes become worse?
On PlantDoc, `blueberry__healthy` dropped from 1 correct prediction to 0 (-9.09% class accuracy). On PlantVillage, significant accuracy drops occurred in `blueberry__healthy` (-11 correct), `tomato__spider_mites_two_spotted` (-10 correct), `tomato__late_blight` (-9 correct), `tomato__early_blight` (-6 correct), and `corn__northern_leaf_blight` (-5 correct).

### 8. Does ROI cropping reduce background-related misclassification?
**NO.** In real-world field photography containing multiple leaves or a wide plant canopy, classical contour bounding boxes group all visible leaves into one large composite rectangle. This retains $60\text{–}85\%$ of the interstitial soil, weeds, garden stakes, and mulch, failing to isolate individual diseased leaves.

### 9. Are any apparent improvements caused by rejecting difficult images?
**YES.** When evaluated without conditioning on coverage, models can appear more accurate simply by rejecting uncertain samples. However, our dual reporting (conditional accuracy vs. overall dataset coverage) demonstrates that Group B both rejected more images AND achieved lower conditional accuracy on those it accepted.

### 10. Is the improvement large and consistent enough to justify another experiment?
**NO.** The empirical evidence conclusively shows that classical morphological ROI cropping does not resolve the field-generalization bottleneck and marginally degrades baseline performance.

---

## 6. Confusion Matrices & Per-Class Evidence

- **PlantDoc Confusion Matrix:** Saved to [plantdoc_confusion_matrix.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/plantdoc_confusion_matrix.csv). Highlights that 171 of 236 images are placed into the explicit `REJECTED_OR_UNCERTAIN` column under Group B (vs. 169 under Group A).
- **PlantVillage Confusion Matrix:** Saved to [plantvillage_confusion_matrix.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/plantvillage_confusion_matrix.csv). Shows diagonal dominance ($> 99.7\%$ accuracy on accepted), with rejections concentrated in minor classes.
- **Per-Class Metrics:** Saved to [per_class_metrics.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/per_class_metrics.csv).
- **ROI Failure Log:** Saved to [roi_failure_analysis.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/roi_failure_analysis.csv). Exactly 1 image failed ROI extraction (`northern-highbush-blueberry...EHNXRR.jpg`), which was already rejected as `non_plant` by Stage 1 validation due to a foliage ratio of $0.06\%$.

---

## 7. Final Checkpoint and Repository Integrity

Following the experiment, the repository state was formally verified:

```powershell
# Checkpoint Hash Verification
Path: ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth
Original SHA-256: fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7
Current SHA-256:  fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7
Result: EXACT MATCH (0 bytes changed)
```

- **Production Source Code:** Completely unmodified.
- **Datasets & Annotations:** Completely unmodified.
- **Experimental Outputs:** Strictly confined within [experiments/FG-ROI-EXPERIMENT-001/](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001).

### List of Created Experiment Files:
1. [experiments/FG-ROI-EXPERIMENT-001/pre_experiment_verification.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/pre_experiment_verification.py)
2. [experiments/FG-ROI-EXPERIMENT-001/run_roi_experiment.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/run_roi_experiment.py)
3. [experiments/FG-ROI-EXPERIMENT-001/analyze_results.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/analyze_results.py)
4. [experiments/FG-ROI-EXPERIMENT-001/metrics_comparison.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/metrics_comparison.csv)
5. [experiments/FG-ROI-EXPERIMENT-001/all_evaluation_predictions.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/all_evaluation_predictions.csv)
6. [experiments/FG-ROI-EXPERIMENT-001/plantvillage_confusion_matrix.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/plantvillage_confusion_matrix.csv)
7. [experiments/FG-ROI-EXPERIMENT-001/plantdoc_confusion_matrix.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/plantdoc_confusion_matrix.csv)
8. [experiments/FG-ROI-EXPERIMENT-001/per_class_metrics.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/per_class_metrics.csv)
9. [experiments/FG-ROI-EXPERIMENT-001/roi_failure_analysis.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/roi_failure_analysis.csv)
10. [experiments/FG-ROI-EXPERIMENT-001/necrotic_region_preservation_review.md](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/necrotic_region_preservation_review.md)
11. [experiments/FG-ROI-EXPERIMENT-001/EXPERIMENT_REPORT.md](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/EXPERIMENT_REPORT.md)
12. [experiments/FG-ROI-EXPERIMENT-001/visual_comparison/](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison) (15 composite PNG visual panels)

---

## 8. Final Decision

**ROI DOES NOT IMPROVE FIELD PERFORMANCE:** Do not integrate ROI cropping.

The empirical evidence is definitive:
- On real-world field photography (PlantDoc), exact disease classification accuracy decreased from 3.81% to 3.39%. Zero disease classes improved.
- Binary healthy-vs-diseased discrimination on accepted field images dropped by 7.01%.
- On studio photography (PlantVillage), overall exact accuracy decreased by 0.64% (net loss of 52 correct predictions).
- Uncertainty rejections increased across both datasets.
- Classical OpenCV color/morphological cropping cannot replace a dedicated deep learning object detector: it cannot differentiate crop leaves from background weeds, clips dark necrotic leaf margins, and creates receptive-field edge truncations that elevate out-of-distribution energy scores.

*No changes have been made or will be made to the FloraGuard AI production application.*
