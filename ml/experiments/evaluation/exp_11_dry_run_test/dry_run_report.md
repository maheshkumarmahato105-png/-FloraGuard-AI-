# Exp-11 Revised Three-Image Pilot Audit Report (Stage 1B)

- **Experiment ID:** `exp_11_dry_run_test` (Stage 1B Revised)
- **Scope:** Algorithmic verification of complementary digital topology, structural envelope prior, candidate bounded hole infilling, secondary component preservation, and 6-panel audit comparison tiles.
- **Model Interaction:** **Zero PyTorch imports, zero checkpoint reading, zero model inference.**

---

## 1. Summary of Dual-Mask Results

| Sample ID | Provenance | Base Cov | Raw Cut Cov | Cleaned Cov | Raw LCC | Cleaned LCC | Infilled Holes | Flags | Structural Feasibility |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `sample_01_healthy_green` | `GRABCUT_COMPLETED` | 34.4% | 36.78% | 36.78% | 1.0 | 1.0 | 2 | `NONE` | **STRUCTURALLY_FEASIBLE** |
| `sample_02_yellow_brown_lesions` | `GRABCUT_COMPLETED` | 49.82% | 43.36% | 43.31% | 0.9988 | 1.0 | 4 | `NONE` | **STRUCTURALLY_FEASIBLE** |
| `sample_03_difficult_field_image` | `GRABCUT_COMPLETED` | 43.07% | 31.79% | 31.78% | 0.9999 | 1.0 | 6 | `NONE` | **STRUCTURALLY_FEASIBLE** |

---

## 2. Detailed Sample-by-Sample Metric Breakdown

### sample_01_healthy_green: Apple Leaf (Single Green Leaf)
- **Path:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Apple leaf/20180511_090912-14gtw8a-e1526047952754.jpg`
- **Native Dimensions:** 2988x5312 (Working: 288x512)
- **Execution Time:** 0.4189 seconds
- **Provenance:** `GRABCUT_COMPLETED` (Fallback Reason: `NONE`)
- **Structural Status:** `STRUCTURALLY_FEASIBLE`
- **Trimap Distribution:** GC_BGD=14.66%, GC_PR_BGD=43.0%, GC_PR_FGD=26.26%, GC_FGD=16.07% (23702 seeds)
- **Infilling & Cleanup Impact:** Infilled Holes = 2 (2 px), Removed Noise Components = 0
- **Metric Progression (Baseline -> Raw Cut -> Cleaned):**
  - Coverage: 34.4% -> 36.78% -> 36.78%
  - Connected Components: 2 -> 1 -> 1
  - LCC Ratio: 0.8315 -> 1.0 -> 1.0
  - Hole Ratio: 0.0 -> 0.0 -> 0.0
  - Centroid Offset (Norm): 0.0233 -> 0.0818 -> 0.0818
- **6-Panel Comparison Tile:** [sample_01_healthy_green_audit_comparison_tile.png](ml/experiments/evaluation/exp_11_dry_run_test\sample_01_healthy_green_audit_comparison_tile.png)

### sample_02_yellow_brown_lesions: Corn Rust Leaf (Brown/Yellow Pustules)
- **Path:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Corn rust leaf/0796.39maizerust.jpg`
- **Native Dimensions:** 432x287 (Working: 512x340)
- **Execution Time:** 1.7618 seconds
- **Provenance:** `GRABCUT_COMPLETED` (Fallback Reason: `NONE`)
- **Structural Status:** `STRUCTURALLY_FEASIBLE`
- **Trimap Distribution:** GC_BGD=15.98%, GC_PR_BGD=17.28%, GC_PR_FGD=55.59%, GC_FGD=11.16% (19428 seeds)
- **Infilling & Cleanup Impact:** Infilled Holes = 4 (12 px), Removed Noise Components = 17
- **Metric Progression (Baseline -> Raw Cut -> Cleaned):**
  - Coverage: 49.82% -> 43.36% -> 43.31%
  - Connected Components: 6 -> 18 -> 1
  - LCC Ratio: 0.9987 -> 0.9988 -> 1.0
  - Hole Ratio: 0.0 -> 0.0 -> 0.0
  - Centroid Offset (Norm): 0.0119 -> 0.0112 -> 0.0112
- **6-Panel Comparison Tile:** [sample_02_yellow_brown_lesions_audit_comparison_tile.png](ml/experiments/evaluation/exp_11_dry_run_test\sample_02_yellow_brown_lesions_audit_comparison_tile.png)

### sample_03_difficult_field_image: Tomato Late Blight (Complex Field Foliage)
- **Path:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Tomato leaf late blight/110822-206-Tomato-blight.jpg`
- **Native Dimensions:** 750x499 (Working: 512x341)
- **Execution Time:** 1.3474 seconds
- **Provenance:** `GRABCUT_COMPLETED` (Fallback Reason: `NONE`)
- **Structural Status:** `STRUCTURALLY_FEASIBLE`
- **Trimap Distribution:** GC_BGD=15.95%, GC_PR_BGD=16.82%, GC_PR_FGD=59.88%, GC_FGD=7.35% (12833 seeds)
- **Infilling & Cleanup Impact:** Infilled Holes = 6 (7 px), Removed Noise Components = 6
- **Metric Progression (Baseline -> Raw Cut -> Cleaned):**
  - Coverage: 43.07% -> 31.79% -> 31.78%
  - Connected Components: 3 -> 7 -> 1
  - LCC Ratio: 1.0 -> 0.9999 -> 1.0
  - Hole Ratio: 0.0 -> 0.0 -> 0.0
  - Centroid Offset (Norm): 0.0478 -> 0.0957 -> 0.0957
- **6-Panel Comparison Tile:** [sample_03_difficult_field_image_audit_comparison_tile.png](ml/experiments/evaluation/exp_11_dry_run_test\sample_03_difficult_field_image_audit_comparison_tile.png)

---

## 3. Human Review Instructions (Tri-State Rubric)

Each 6-panel comparison tile must be evaluated across the six formal semantic dimensions:
1. **Target-Leaf Completeness:** Is >= 90% of the visible primary leaf blade intact? (REJECT_INCOMPLETE_LEAF)
2. **Diagnostic Lesion Preservation:** Are diagnostic lesions preserved without artificial punch-outs? (REJECT_LESION_EXCLUDED)
3. **Background Leakage:** Is non-vegetative background <= 5% of foreground area? (REJECT_BACKGROUND_LEAKAGE)
4. **Instance Isolation:** Does the primary leaf constitute >= 85% of foreground area? (REJECT_INSTANCE_BLEED)
5. **Boundary Fidelity:** Are leaf margins clean without artificial staircasing/haloing? (REJECT_POOR_BOUNDARY)
6. **Diagnostic Integrity:** Does the isolated leaf preserve key pathology? (REJECT_DIAGNOSTIC_LOSS)

> [!IMPORTANT]
> Any unresolved ambiguity must be recorded as `FLAG_UNCERTAIN` or rejected under `REJECT_UNRESOLVED_AMBIGUITY`. No sample may be forced to pass.
