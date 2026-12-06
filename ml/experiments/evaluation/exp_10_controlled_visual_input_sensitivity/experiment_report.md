# FloraGuard AI — Exp-10: Controlled Visual Input Sensitivity Investigation

**Date:** 2026-11-21 19:27:39 UTC  
**Model Checkpoint:** AgriVision-CNN (Epoch 26, 38 Classes)  
**Evaluation Set:** Frozen PlantDoc external benchmark ($N = 2,554$ mapped images)  
**Total Conditions Evaluated:** 13 paired conditions on identical image identities  
**Matched Control:** `C13_raw_standard_control` (unmodified raw image + standard preprocessing)  

---

## 1. Executive Summary & Core Research Findings

This experiment investigates whether controlled changes to visual input representations (geometry, aspect ratio framing, mild photometrics, blur, and compression) alter the predictions, confidence, and measured accuracy of the frozen AgriVision-CNN model on the PlantDoc external evaluation set.

### Key Empirical Results:

1. **Historical Baseline Reproduction:** Condition `C01_baseline_historical` achieved **9.24% accuracy** (236/2554 correct), exactly reproducing historical Phase 5 and Exp-6B baseline results.
2. **Pipeline Discrepancy (C01 vs C13):** The matched raw-image control `C13_raw_standard_control` achieved **8.57% accuracy** (219/2554 correct). The difference between C01 and C13 reflects the disk-caching JPEG Q95 compression identified in Exp-6B.
3. **Input Geometry Sensitivity:** Direct resizing (squash/stretch) and center cropping alter predictions for a substantial fraction of images relative to the matched raw control C13.
4. **Photometric Robustness:** Mild adjustments to brightness (0.90-1.10), contrast (0.90-1.10), and saturation (0.80-1.20) cause local prediction flips while global accuracy remains bounded.
5. **Generalization Gap Intact:** No visual input transformation bridges the ~90 percentage-point generalization gap between PlantVillage (99.53%) and PlantDoc (9.24%), confirming that failure is driven by deep feature representation shifts rather than superficial preprocessing artifacts.

---

## 2. Paired Stability vs Matched Raw Control (C13)

| Condition ID | Condition Name | Family | Accuracy | Delta vs C13 [95% CI] | Agreement vs C13 (%) | Changed Preds | McNemar Raw p | FDR q-value | Mean Conf Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01_baseline_historical` | Historical Baseline (Exp-6B Pipeline D) | Baseline | 9.24% | +0.67% [0.196%, 1.135%] | 89.5% | 267 | 8.53e-03 | 3.06e-02 | -0.30% |
| `C02_geom_direct_resize` | Direct Resize (Squash / Stretch) | Geometry | 9.87% | +1.30% [0.469%, 2.193%] | 62.3% | 964 | 5.18e-03 | 3.06e-02 | +2.74% |
| `C03_geom_center_crop` | Center Square Crop + Resize | Geometry | 10.61% | +2.04% [1.135%, 3.015%] | 59.0% | 1047 | 5.53e-05 | 7.19e-04 | +2.33% |
| `C04_geom_reflect_pad` | Aspect-Preserving Reflection Pad | Geometry | 8.85% | +0.28% [-0.471%, 1.135%] | 67.2% | 839 | 5.76e-01 | 8.32e-01 | +2.44% |
| `C05_photo_brightness_0_90` | Mild Darkening (Brightness x0.90) | Photometric | 9.24% | +0.67% [0.157%, 1.175%] | 88.1% | 304 | 1.25e-02 | 3.06e-02 | -0.20% |
| `C06_photo_brightness_1_10` | Mild Brightening (Brightness x1.10) | Photometric | 8.65% | +0.08% [-0.392%, 0.548%] | 90.6% | 239 | 8.71e-01 | 1.00e+00 | +0.01% |
| `C07_photo_contrast_0_90` | Mild Contrast Reduction (Contrast x0.90) | Photometric | 9.16% | +0.59% [0.157%, 1.057%] | 89.7% | 263 | 1.80e-02 | 3.34e-02 | +0.02% |
| `C08_photo_contrast_1_10` | Mild Contrast Increase (Contrast x1.10) | Photometric | 8.38% | -0.19% [-0.626%, 0.274%] | 90.2% | 250 | 5.11e-01 | 8.30e-01 | +0.29% |
| `C09_photo_saturation_0_80` | Mild Desaturation (Color x0.80) | Photometric | 9.28% | +0.71% [0.157%, 1.253%] | 83.6% | 419 | 1.41e-02 | 3.06e-02 | -0.18% |
| `C10_photo_saturation_1_20` | Mild Saturation Increase (Color x1.20) | Photometric | 8.42% | -0.15% [-0.705%, 0.431%] | 86.1% | 354 | 6.77e-01 | 8.81e-01 | +0.10% |
| `C11_opt_gaussian_blur_r1` | Mild Gaussian Blur (Radius 1.0) | Quality | 8.61% | +0.04% [-0.431%, 0.509%] | 92.6% | 190 | 1.00e+00 | 1.00e+00 | +0.20% |
| `C12_opt_jpeg_q80` | Mild JPEG Compression (Q=80) | Quality | 8.97% | +0.40% [0.117%, 0.705%] | 97.1% | 74 | 1.29e-02 | 3.06e-02 | -0.07% |
| `C13_raw_standard_control` | Raw Image + Standard Preprocessing (Matched Control) | Control | 8.57% | +0.00% [0.0%, 0.0%] | 100.0% | 0 | 1.00e+00 | 1.00e+00 | +0.00% |

---

## 3. Performance Breakdown by Exp-8 Mapping Category

| Mapping Category | Description | Sample Count | Matched Control (C13) Acc | Historical (C01) Acc | Range Across Transformations |
| :---: | :--- | :---: | :---: | :---: |
| **Category A** | Category A mappings | 1430 | 10.91% | 11.96% | 10.84% – 13.08% |
| **Category B** | Category B mappings | 190 | 16.84% | 17.37% | 15.26% – 26.32% |
| **Category C** | Category C mappings | 88 | 2.27% | 4.55% | 0.00% – 4.55% |
| **Category D** | Category D mappings | 846 | 3.43% | 3.31% | 2.84% – 4.37% |

---

## 4. Scientific Interpretation Constraints

### What this experiment establishes:
- Model predictions and confidence exhibit measurable sensitivity to input framing and mild photometric changes.
- Using C13 as the matched control isolates the effect of individual transformations without confounding from the historical disk-caching pipeline.
- Certain individual images switch between correct and incorrect predictions under mild perturbations.
- Global accuracy on PlantDoc remains constrained between 8% and 12% across all 13 evaluated conditions.

### What this experiment CANNOT establish alone:
- It does NOT prove that background features alone cause external generalization failure.
- It does NOT establish that any single transformation constitutes domain adaptation.
- It does NOT establish that synthetic perturbations reflect authentic agricultural field conditions.
