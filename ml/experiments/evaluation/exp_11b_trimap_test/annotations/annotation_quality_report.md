# Exp-11B: Independent Reference Annotation Quality Review Report

**Document ID:** `EXP-11B-ANN-QUAL-001`  
**Date:** 2026-11-22  
**Status:** Frozen Reference Baseline (Pre-Execution Audit)  
**Experiment Scope:** Exp-11B Controlled Trimap Initialization Test  
**Isolation Guarantee:** Independent evaluation ground truth only. Zero exposure to segmentation inputs.

---

## 1. Executive Summary

This report establishes and cryptographically freezes the independent evaluation reference annotations for the three pilot images evaluated in **Exp-11B (Controlled Trimap Initialization Test)**.

Following the Gate 4 failure analysis of Exp-11 Sample 3 (where the central necrotic late blight lesion was excluded from the foreground segmentation mask), Exp-11B investigates whether modifying GrabCut trimap initialization (`GC_BGD` restricted to the outer 5% frame, `GC_PR_FGD` for the interior, and central vegetation seeds as `GC_FGD`) resolves lesion exclusion without causing background leakage.

To objectively evaluate Condition A (frozen Exp-11 control) versus Condition B (candidate trimap), independent reference annotations have been created for all three pilot samples, completely decoupled from algorithmic segmentation priors.

---

## 2. Inventory of Reference Annotations

All masks are stored as single-channel 8-bit PNG images (`uint8` with values `{0, 255}`) matching native image dimensions:

| Sample ID | Native Dimensions | Reference Mask File | Target Feature | Pixel Count | Area Share | Spatial Distribution / Bounding Box |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **`sample_01`** (Apple Healthy) | $5312 \times 2988$ | `sample_01_background_core.png` | Confident Wood Table BG | 600,000 px | 3.78% | Two slats: $[y: 2900\text{--}3400, x: 200\text{--}800]$ & $[y: 4300\text{--}4800, x: 2100\text{--}2700]$ |
| **`sample_02`** (Corn Rust) | $287 \times 432$ | `sample_02_background_core.png` | Confident Margin Void BG | 2,450 px | 1.98% | Right margin void: $[y: 25\text{--}95, x: 375\text{--}410]$ |
| **`sample_03`** (Tomato Blight) | $499 \times 750$ | `sample_03_lesion_core.png` | Confident Lesion Core | 15,874 px | 4.24% | Centroid: $(344.5, 219.0)$, bbox: $[x: 260, y: 172, w: 207, h: 107]$ |
| **`sample_03`** (Tomato Blight) | $499 \times 750$ | `sample_03_lesion_penumbra.png` | Ambiguous Lesion Penumbra | 4,908 px | 1.31% | 5-pixel morphological dilation halo around core |
| **`sample_03`** (Tomato Blight) | $499 \times 750$ | `sample_03_background_core.png` | Confident Soil Void BG | 3,729 px | 1.00% | Centroid: $(156.5, 257.9)$, bbox: $[x: 119, y: 220, w: 91, h: 81]$ |

---

## 3. Border Foliage Audit & 3-Tier Classification Findings

The outer 5% border frame ($\partial \Omega_{0.05}$) was independently audited for foliage presence across all three samples using both Otsu vegetation segmentation on Excess Green ($\text{ExG} = 2G - R - B$) and raw positive greenness ($\text{ExG} > 0$):

$$\text{Border Frame Widths: } \delta_y = \text{round}(0.05 \cdot H), \quad \delta_x = \text{round}(0.05 \cdot W)$$

$$\text{Foliage Frame Ratio: } r_{\text{frame}} = \frac{|\partial \Omega_{0.05} \cap \mathcal{V}|}{|\partial \Omega_{0.05}|}$$

### Audit Measurements

| Sample ID | Total Frame Pixels | Otsu Foliage Pixels | Frame Foliage Ratio | ExG > 0 Pixels | Frame ExG > 0 Ratio | Audit Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sample_01`** (Apple) | 3,014,056 | 411,374 | **13.65%** | 1,801,120 | 59.76% | **Tier 2** ($> 5\%$ and $\le 15\%$) |
| **`sample_02`** (Corn) | 23,492 | 10,255 | **43.65%** | 23,443 | 99.79% | **Tier 3** ($> 15\%$) |
| **`sample_03`** (Tomato) | 71,624 | 49,825 | **69.56%** | 71,606 | 99.97% | **Tier 3** ($> 15\%$) |

### Three-Tier Border Handling Rules

1. **Tier 1 ($\le 5\%$ foliage):** Passes the border audit automatically. The 5% outer frame is safely dominated by non-plant background.
2. **Tier 2 ($> 5\%$ and $\le 15\%$):** **Border Foliage Audit Flag**. Real foliage intersects the border margin. Requires explicit reviewer inspection and authorization prior to acceptance.
   - *Sample 1 Status:* Classified as Tier 2 (13.65%). The apple branch tips slightly reach the top-center border.
3. **Tier 3 ($> 15\%$):** **Fails Candidate Trimap Boundary Rule**. Field images where crop foliage naturally spans across the camera frame cannot tolerate hardcoding the outer 5% frame to `cv2.GC_BGD` without artificially amputating genuine leaf blades.
   - *Sample 2 & Sample 3 Status:* Both are classified as Tier 3 (43.65% and 69.56%). This proves that hardcoded border `GC_BGD` is **not a viable universal segmentation strategy for unconstrained agricultural field photography**.

---

## 4. Methodological Precision & Disambiguation

### 4.1 Sampled Background False-Positive Rate (SB-FPR)
To prevent misleading claims of whole-image background accuracy, the metric previously described as Background Leakage Ratio (BLR) is formalized as:

$$\text{SB-FPR} = \frac{|\mathcal{M}_{\text{cleaned}} \cap \mathcal{B}_{\text{core}}|}{|\mathcal{B}_{\text{core}}|}$$

Where:
- $\mathcal{B}_{\text{core}}$ is the independently verified, manually reviewed confident background ROI (e.g. wooden table slats in Sample 1, right margin void in Sample 2, soil void in Sample 3).
- $\text{SB-FPR}$ explicitly measures false-positive leakage *only* within the annotated confident-background ROIs, not the entire image canvas.

### 4.2 Confident Lesion Core vs. Ambiguous Penumbra Buffer
Necrotic lesions often exhibit gradual, fuzzy transitions from dark brown desiccated core to chlorotic yellow/green halo tissue. To ensure mathematical rigor:
- **Lesion Core ($\mathcal{L}_{\text{core}}$):** Confident necrotic tissue defined by strict colorimetric and morphological constraints ($\text{ExG} < 10$, $R \ge G - 2$, $B < G + 5$, solid contiguous CC). Area: 15,874 px.
- **Lesion Penumbra ($\mathcal{L}_{\text{penumbra}}$):** Ambiguous boundary zone generated via a 5-pixel morphological dilation halo ($\text{dilate}_{9 \times 9}(\mathcal{L}_{\text{core}}) \setminus \mathcal{L}_{\text{core}}$). Area: 4,908 px.
- **Scoring Isolation:** The primary **Lesion Retention Rate (LRR)** evaluates strictly against $\mathcal{L}_{\text{core}}$:

$$\text{LRR} = \frac{|\mathcal{M}_{\text{cleaned}} \cap \mathcal{L}_{\text{core}}|}{|\mathcal{L}_{\text{core}}|}$$

Ambiguous penumbra pixels are excluded from the denominator of LRR and reported separately to prevent boundary noise from biasing the evaluation.

### 4.3 Perimeter Attachment Ratio (PAR) as a Sanity-Check Metric
Perimeter Attachment Ratio measures the fraction of mask perimeter contacting the border frame:

$$\text{PAR} = \frac{|\partial \mathcal{M} \cap \partial \Omega|}{|\partial \mathcal{M}|}$$

- **PAR Interpretation:** A zero value ($\text{PAR} = 0$) is expected for isolated objects centered within the canvas (e.g. Sample 1 apple branch) and does **not** indicate algorithmic failure provided that $\text{SB-FPR} \le 0.05$ and $\text{IoU}$ criteria are satisfied.
- Conversely, for full-frame field images (Samples 2 and 3), a sudden collapse of PAR to 0 under Condition B would confirm that the hardcoded 5% border background artificially clipped boundary-attached foliage.

---

## 5. Engineering Target vs. Scientific Finding

Condition B (outer 5% `GC_BGD`, interior `GC_PR_FGD`, central green `GC_FGD`) is an **engineering intervention test**, not a candidate universal segmentation algorithm:
- If Condition B successfully recovers the 15,874 px necrotic lesion in Sample 3 while maintaining $\text{SB-FPR} \le 0.05$, it provides empirical evidence that GrabCut's failure was caused by GMM background contamination in `GC_PR_BGD`, rather than an intrinsic inability of the graph cut algorithm to separate foliage from background.
- Because Samples 2 and 3 exhibit Tier 3 border foliage ratios ($> 15\%$), Condition B cannot be deployed to production as-is. It serves to isolate the specific causal mechanism of lesion exclusion and guide the formal Stage 2A architecture.

---

## 6. Algorithmic Integrity & Pipeline Isolation

1. **Strict Reference Data Isolation:** The reference masks generated in `ml/experiments/evaluation/exp_11b_trimap_test/annotations/` are strictly isolated from the segmentation pipeline. No script or function in `ml/src/evaluation/` is permitted to read or consume these masks during mask generation.
2. **Evaluation-Only Access:** The reference masks may only be loaded in post-processing evaluation functions to compute LRR, SB-FPR, and boundary metrics.
3. **Fixed Deterministic Seeding:** When Exp-11B script execution is authorized, OpenCV RNG must be explicitly seeded (`cv2.setRNGSeed(42)`) in both Condition A and Condition B to guarantee complete algorithmic reproducibility.

---

## 7. Cryptographic Manifest (SHA-256 Freeze)

All files in `ml/experiments/evaluation/exp_11b_trimap_test/annotations/` are cryptographically frozen:

```json
{
  "manifest_version": "1.0",
  "experiment_id": "Exp-11B",
  "hash_algorithm": "SHA-256",
  "file_count": 9,
  "files": {
    "annotation_metadata.json": {
      "sha256": "75c480d1115429a078ddde55e0a15d212101b9255084d60586c95b6534ddaf3c",
      "size_bytes": 4229
    },
    "sample_01_annotation_preview.png": {
      "sha256": "2f4830f22c385257fc9a9de6bb225d2eeb918e200e80ad1477bff4a3fe694e2c",
      "size_bytes": 1232172
    },
    "sample_01_background_core.png": {
      "sha256": "e1c91f0b9f8b7656422e95d0519a147e2092faa1acb6594c21eea9a5fa2731cd",
      "size_bytes": 28963
    },
    "sample_02_annotation_preview.png": {
      "sha256": "8f530ebca95191ddd5b8e520e995c6a87e71c81f506347004f620b1a243c9b20",
      "size_bytes": 788332
    },
    "sample_02_background_core.png": {
      "sha256": "6cab7e7b069a76278e9e9e3bc5a393adabbb9342a1224da684936640a69c945e",
      "size_bytes": 911
    },
    "sample_03_annotation_preview.png": {
      "sha256": "bca4deb51b07cb9423118b32dc9f98823aec0ec1dfaa8aeb0cde2d600276b255",
      "size_bytes": 638349
    },
    "sample_03_background_core.png": {
      "sha256": "19726a7425e363743f7e5eb9b041980f4ffa21aaeb6dba9f223db2186fa243ba",
      "size_bytes": 1893
    },
    "sample_03_lesion_core.png": {
      "sha256": "54f38b94b3ae3eaeb71eaee55bc7d8db383321bc7a8e4f02ff1be8912bd69993",
      "size_bytes": 2728
    },
    "sample_03_lesion_penumbra.png": {
      "sha256": "ce34724f7a55008d502bafcb82af3128f9d2eeac38d22a10bfb5ac465ae1344a",
      "size_bytes": 3446
    }
  }
}
```

---
*Report compiled and certified by FloraGuard AI Scientific Evaluation Suite.*
