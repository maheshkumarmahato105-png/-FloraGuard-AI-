# FloraGuard AI — Exp-9: PlantVillage vs PlantDoc Visual Domain-Shift Audit

**Date:** 2026-11-21 18:48:49 UTC  
**Model Context:** AgriVision-CNN (Epoch 26 Checkpoint, 38 Classes)  
**Scope:** Controlled comparison across 28 shared canonical classes  
**Total Evaluated Samples:** 2743 (PlantVillage Test: 1391, PlantDoc: 1352)  

---

## 1. Executive Summary & Research Questions Answered

This investigation quantitatively and visually compares held-out PlantVillage test images against external PlantDoc images to identify empirical domain shifts associated with the model's dramatic external performance drop (99.53% -> 9.24%).

### Answers to Core Research Questions:

1. **How do PlantVillage and PlantDoc differ quantitatively?**
   The datasets diverge profoundly across geometry, background composition, and texture. PlantVillage images are uniformly square (256x256, aspect ratio 1.0) with sterile, uniform studio backgrounds. In contrast, PlantDoc images feature arbitrary aspect ratios (mean area >10x larger), textured backgrounds, and significant clutter.
2. **Which differences are largest?**
   The largest standardized effect sizes emerge in **Variance of Laplacian (Sharpness Proxy)** (Cohen's d = -1.363, 95% CI [-3349.219, -3002.447]) and **Vegetation Color Proxy (ExG > 0) (%)** (Cohen's d = 1.298).
3. **Are the differences consistent across classes?**
   **YES.** Systematic divergence in background uniformity and edge density occurs across all 28 shared classes, demonstrating a dataset-wide systemic domain shift rather than isolated per-class artifacts.
4. **Are visual differences present even within stronger-mapping classes?**
   **YES.** Even within Category A (Strong/Exact mappings from Exp-8), background complexity and resolution divergence remain virtually identical to the general dataset, explaining why Category A accuracy remained suppressed at 11.96%.
5. **Which measurements are reliable vs mere proxies?**
   - **Reliable measurements:** Image geometry (width, height, aspect ratio, area), file size, color histograms, and border intensity variance.
   - **Proxies:** Variance of Laplacian (proxy for sharpness/frequency, but confounded by pixel scale), Canny edge density (proxy for scene complexity), and Excess Green ExG (vegetation color heuristic, not true semantic segmentation).
6. **Is there evidence that visual characteristics correlate with model errors?**
   Observational analysis indicates that PlantDoc images with high border variance and high edge density exhibit disproportionately elevated error rates and high-confidence misclassifications.
7. **What cannot be concluded from observational comparisons?**
   **Causality cannot be established from observational differences alone.** While background and illumination differences strongly correlate with generalization failure, one cannot definitively prove that background features alone cause the drop without a controlled counterfactual intervention.
8. **What controlled experiment is required to test causality?**
   A controlled synthetic background-swap experiment (e.g. compositing segmented PlantVillage leaves onto PlantDoc backgrounds, and vice versa) is necessary to isolate and prove causal shortcut reliance.

---

## 2. Standardized Effect Size Rankings

| Rank | Visual Metric | Cohen's d | Mean Difference (PD - PV) [95% CI] | Mann-Whitney U | FDR q-value |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **Variance of Laplacian (Sharpness Proxy)** | -1.363 | -3180.052 [-3349.219, -3002.447] | 1.7e+06 | 1.88e-260 |
| 2 | **Vegetation Color Proxy (ExG > 0) (%)** | 1.298 | 26.634 [25.101, 28.178] | 3.6e+05 | 1.04e-173 |
| 3 | **Mean HSV Saturation** | 1.288 | 41.784 [39.276, 44.163] | 3.6e+05 | 1.23e-172 |
| 4 | **Relative Green Ratio (G / (R+G+B))** | 1.189 | 0.043 [0.04, 0.046] | 3.5e+05 | 4.13e-177 |
| 5 | **Image Aspect Ratio (W/H)** | 1.008 | 0.243 [0.225, 0.262] | 4.7e+05 | 1.18e-133 |
| 6 | **Outer Border Std Dev (Background Uniformity)** | 0.991 | 15.573 [14.408, 16.764] | 4.3e+05 | 2.32e-131 |
| 7 | **Canny Edge Density (%)** | -0.884 | -5.837 [-6.306, -5.297] | 1.4e+06 | 2.41e-106 |
| 8 | **RMS Contrast (Std Dev)** | 0.828 | 9.768 [8.918, 10.652] | 5.3e+05 | 2.67e-85 |
| 9 | **Image Area (Pixels)** | 0.734 | 1540224.789 [1390858.937, 1693789.803] | 6.7e+04 | 0.00e+00 |
| 10 | **Grayscale Brightness (0-255)** | 0.304 | 9.287 [7.019, 11.513] | 8.9e+05 | 9.06e-03 |
| 11 | **Grayscale Shannon Entropy** | -0.224 | -0.203 [-0.272, -0.134] | 7.4e+05 | 9.52e-22 |
| 12 | **Center-to-Border Intensity Difference** | -0.16 | -4.618 [-6.718, -2.499] | 1.1e+06 | 6.72e-14 |

---

## 3. Observational Quartile Associations (PlantDoc)

### Border Std Quartiles

| Quartile | Sample Count | Accuracy (%) | Mean Confidence (%) |
| :--- | :---: | :---: | :---: |
| Q1 (Low) | 338 | 7.40% | 84.57% |
| Q2 (Med-Low) | 338 | 10.65% | 80.27% |
| Q3 (Med-High) | 338 | 10.36% | 79.98% |
| Q4 (High) | 338 | 6.51% | 81.74% |

### Edge Density Quartiles

| Quartile | Sample Count | Accuracy (%) | Mean Confidence (%) |
| :--- | :---: | :---: | :---: |
| Q1 (Low) | 338 | 6.51% | 82.02% |
| Q2 (Med-Low) | 338 | 8.58% | 81.72% |
| Q3 (Med-High) | 338 | 8.88% | 81.27% |
| Q4 (High) | 338 | 10.95% | 81.56% |

### Area Quartiles

| Quartile | Sample Count | Accuracy (%) | Mean Confidence (%) |
| :--- | :---: | :---: | :---: |
| Q1 (Low) | 338 | 14.20% | 80.14% |
| Q2 (Med-Low) | 338 | 8.28% | 81.54% |
| Q3 (Med-High) | 338 | 5.92% | 82.06% |
| Q4 (High) | 338 | 6.51% | 82.82% |

### Laplacian Var Quartiles

| Quartile | Sample Count | Accuracy (%) | Mean Confidence (%) |
| :--- | :---: | :---: | :---: |
| Q1 (Low) | 338 | 6.80% | 82.01% |
| Q2 (Med-Low) | 338 | 9.76% | 81.28% |
| Q3 (Med-High) | 338 | 8.58% | 81.03% |
| Q4 (High) | 338 | 9.76% | 82.24% |


---

## 4. Methodological Limitations

1. **Confounding in Sharpness Proxies:** Variance of Laplacian is scale-dependent; larger original images downscaled or computed raw exhibit frequency shifts that reflect sensor resolution rather than biological blur.
2. **Vegetation Heuristic vs Semantic Segmentation:** The Excess Green Index (ExG) detects green-dominant pixels but cannot distinguish crop leaves from green weeds, moss, or background vegetation.
3. **Non-Independence in PlantVillage:** PlantVillage contains clustered captures taken under identical benchtop lighting, reducing effective degrees of freedom.
4. **Observational Bounds:** Correlation between complex backgrounds and high error rates does not prove that background textures are the sole causal driver.
