# FloraGuard AI — Experiment Exp-7: PlantDoc External Generalization Failure Analysis

**Date:** 2026-11-21 18:22:35 UTC  
**Model Architecture:** AgriVision-CNN (Checkpoint Epoch 26, 38 Classes)  
**Evaluation Set:** External PlantDoc ($N = 2,554$ mapped field images across 28 represented classes)  
**Baseline Test Accuracy:** PlantVillage Test = 99.53% | PlantDoc External = 9.24% (Accuracy drop: -90.29 percentage points)  

---

## 1. Executive Summary

This investigation analyzes the mathematical and observational causes behind the severe performance drop of AgriVision-CNN when tested on real-world field photography from PlantDoc. 

### Key Empirical Findings:
1. **Severe Prediction Imbalance & Class Dominance:**
   - 5 dominant classes account for **57.5% of all model predictions** (`tomato__late_blight`: 438, `tomato__early_blight`: 298, `strawberry__leaf_scorch`: 274, `corn__cercospora_gray_leaf_spot`: 268, `peach__bacterial_spot`: 191).
   - The model predicted absent classes (classes with 0 true instances in PlantDoc) **552 times (21.6% of all test images)**, guaranteeing immediate misclassification.
2. **Gross Model Overconfidence Under Domain Shift:**
   - The model's mean confidence on **incorrect predictions is 81.95%** (median 90.37%).
   - **50.8% of all errors (1,178 images) have confidence $\ge 90\%$**, and **26.7% of errors (618 images) have confidence $\ge 99\%$**.
   - The model does not realize it is guessing out-of-domain; instead, it outputs peak softmax probabilities on foreign backgrounds.
3. **Primary Error Topologies:**
   - **Cross-Species Pathogen Confusion:** Lesions caused by the same genus (e.g. *Phytophthora infestans* causing Late Blight on Potato vs. Tomato) are heavily confused across host plants.
   - **Background Shortcut Collapse:** When exposed to wild field backgrounds (soil, human hands, cluttered weeds, sky), spatial attention and convolutional kernels latch onto high-frequency textural noise and default to dominant classes.
4. **Label Noise in "Healthy" Mappings:**
   - Field photographs originally cataloged under species names alone (e.g., "Apple leaf", "Peach leaf") were mapped to `*_healthy`. In reality, wild leaves frequently contain soil dust, insect damage, or minor non-pathogenic spots, inducing false positive disease predictions.

---

## 2. Hypothesis Evaluation Matrix

Each potential failure cause was evaluated strictly against empirical measurements:

| Hypothesis | Status | Concrete Supporting Evidence |
| :--- | :---: | :--- |
| **1. Background & Context Shortcut Learning** | **SUPPORTED BY EVIDENCE** | PlantVillage was photographed on uniform sterile paper (white/gray); PlantDoc contains natural field backgrounds (soil, weeds, hands). Contact Sheet 5 illustrates how the model's spatial attention misfires when sterile background features are absent. |
| **2. Biological Lesion Overlap Across Species** | **SUPPORTED BY EVIDENCE** | Potato Late Blight is misclassified as Tomato Late Blight in 42 samples; Potato Early Blight as Tomato Early Blight in 22 samples. Both pairs share the exact same causal microorganisms (*P. infestans* and *A. solani*). |
| **3. Absent Target Classes in PlantDoc** | **SUPPORTED BY EVIDENCE** | 10 of 38 model classes have 0 ground-truth examples in PlantDoc. The model predicted 3 of these absent classes 552 times (21.6% of total predictions). |
| **4. Pathological Overconfidence / Miscalibration** | **SUPPORTED BY EVIDENCE** | Median confidence on errors is 90.37%. Over 1,178 errors exceed 90% confidence. Temperature scaling fitted on in-domain validation data fails to suppress out-of-domain overconfidence. |
| **5. Label Noise in "Healthy" Leaf Mappings** | **PARTIALLY SUPPORTED** | Field "healthy" classes show 0% to 7% accuracy. Inspecting "Peach leaf" and "Tomato leaf" samples in Contact Sheet 2 reveals visible non-pathogenic leaf spots and insect nibbles that trick the model into predicting disease. |
| **6. Preprocessing Sensitivity as Root Cause** | **CONTRADICTED BY EVIDENCE** | Experiments Exp-6A and Exp-6B proved that varying resize modes (constant, reflect, edge, center crop) and JPEG compression only shifted accuracy between 8.57% and 10.73%. The ~90% accuracy drop is dominated by representation failure, not preprocessing. |
| **7. Data Leakage / Manifest Bug** | **CONTRADICTED BY EVIDENCE** | Duplicate-group overlap between PlantVillage training and PlantDoc is 0. Mappings are 100% verified. Evaluator script reproduces Phase 5 bit-for-bit (verified in Exp-6B). |

---

## 3. Top Systematic Confusion Pairs

| Rank | True PlantDoc Class | Model Predicted Class | Count | % of True Class | Error Classification |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | `corn__northern_leaf_blight` | `corn__cercospora_gray_leaf_spot` | 66 | 34.7% | Same species, wrong disease/condition |
| 2 | `corn__common_rust` | `corn__cercospora_gray_leaf_spot` | 44 | 37.9% | Same species, wrong disease/condition |
| 3 | `potato__late_blight` | `tomato__late_blight` | 42 | 41.2% | Same disease pathogen, wrong plant species |
| 4 | `tomato__septoria_leaf_spot` | `tomato__early_blight` | 38 | 25.7% | Same species, wrong disease/condition |
| 5 | `tomato__leaf_mold` | `tomato__late_blight` | 34 | 37.8% | Same species, wrong disease/condition |
| 6 | `peach__healthy` | `peach__bacterial_spot` | 31 | 27.9% | Same species, wrong disease/condition |
| 7 | `potato__early_blight` | `tomato__late_blight` | 28 | 24.8% | Different plant species & different disease |
| 8 | `tomato__septoria_leaf_spot` | `strawberry__leaf_scorch` | 25 | 16.9% | Different plant species & different disease |
| 9 | `potato__early_blight` | `tomato__early_blight` | 22 | 19.5% | Same disease pathogen, wrong plant species |
| 10 | `corn__northern_leaf_blight` | `tomato__late_blight` | 21 | 11.1% | Different plant species & different disease |

---

## 4. Visual Evidence Artifacts

The following annotated contact sheets were generated using deterministic sampling (`seed = 42`):

- [`01_correct_predictions.png`](file:///C:/Users/Mahesh Kumar Mahato/Desktop/Plant Disease Detection/ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/visual_audit_contact_sheets/01_correct_predictions.png)
- [`02_incorrect_predictions.png`](file:///C:/Users/Mahesh Kumar Mahato/Desktop/Plant Disease Detection/ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/visual_audit_contact_sheets/02_incorrect_predictions.png)
- [`03_high_confidence_errors.png`](file:///C:/Users/Mahesh Kumar Mahato/Desktop/Plant Disease Detection/ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/visual_audit_contact_sheets/03_high_confidence_errors.png)
- [`04_top_confusion_pairs.png`](file:///C:/Users/Mahesh Kumar Mahato/Desktop/Plant Disease Detection/ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/visual_audit_contact_sheets/04_top_confusion_pairs.png)
- [`05_plantvillage_vs_plantdoc_comparison.png`](file:///C:/Users/Mahesh Kumar Mahato/Desktop/Plant Disease Detection/ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/visual_audit_contact_sheets/05_plantvillage_vs_plantdoc_comparison.png)

---

## 5. Strategic Recommendations for Model Generalization

1. **Do NOT Attempt to "Fix" External Accuracy by Tweaking Preprocessing:**
   Exp-6A and Exp-6B proved that preprocessing only accounts for minor variations (8.57% to 10.73%). The model suffers from fundamental domain shift and background shortcut reliance.
2. **Implement Out-of-Distribution (OOD) Detection:**
   Since the model assigns >90% confidence to foreign field backgrounds, deploying confidence thresholds alone is insufficient. An energy-based or Mahalanobis feature-distance OOD detector should be incorporated to flag uncalibrated field inputs.
3. **Future Experiment (Exp-8): Domain-Adversarial Training / Background Augmentation:**
   To generalize to field imagery, the model must be trained with synthetic background swaps (e.g., segmenting PlantVillage leaves and placing them on diverse wild backgrounds) or fine-tuning with a mixed in-domain and field dataset.
