# Exp-11C: Foliage-Aware Trimap Pipeline Implementation

**Document Version:** `1.0.0-GATE-2C2`  
**Date:** 2026-11-22  
**Status:** Implemented & Statically Verified (Gate 2C-2 Certified)  
**Governing Protocol:** Frozen Revision 005 + Addenda 001, 002, and 003  
**Execution Boundary:** Implementation + Static Verification ONLY. Zero execution on sample cohort. Gate 3C and Gate 4C remain LOCKED.

---

## 1. Overview & Module Architecture

This package implements the three-condition foliage-aware trimap pipeline for Exp-11C, strictly adhering to the frozen scientific framework:

- [constants.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/constants.py): Frozen protocol constants, thresholds, GrabCut label definitions, and formal halt codes.
- [seed_manager.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/seed_manager.py): 
  - `ForegroundSeedGenerator`: Central box component selection, primary erosion, and component-restricted fallback ($\text{Disk}(cx, cy, r=3) \cap C_{\max}$).
  - `C1AutonomousSeedGenerator`: Outer 5% border margin definition, Tier 3 border foliage screening ($r_{\text{frame}} > 0.15 \implies \text{HALT}$), multi-cue consensus filtering, and minimum/maximum quota gates.
  - `C2HumanAssistedSeedManager`: Native-resolution coordinate authority, OpenCV `cv2.fillPoly` scanline rasterization, nearest-neighbor working resize, and the 5-point validation assertion suite.
- [trimap_builder.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/trimap_builder.py): Complete GrabCut state assignment (`cv2.GC_PR_FGD` base canvas, `cv2.GC_BGD` background seeds, `cv2.GC_FGD` foreground seeds, strictly 0 pixels for `cv2.GC_PR_BGD`).
- [post_processor.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/post_processor.py): (8, 4) complementary digital topology, bounded hole infilling ($\le 10\% |C_{\text{LCC}}|$, elimination of tautological enclosure check), descending sorted diagnostic lists, division-by-zero protection (`null` when $|C_{\text{LCC}}| == 0$), and small-noise removal preserving substantial secondary components ($\ge 100\text{ px}$).
- [metrics.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/metrics.py): Formal native-resolution evaluation metrics ($\text{LR}_{\text{core}}$, $\text{LR}_{\text{inclusive}}$, $\text{SB-FPR}$, $\text{PAR}$, coverage, LCC ratio).
- [pipeline.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/pipeline.py): Main pipeline controller managing Condition C0, C1, and C2 paths with strict gate execution permission enforcement.
- [test_static_verification.py](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11c_foliage_aware_trimap/test_static_verification.py): Comprehensive static verification test suite executing on synthetic in-memory arrays.

---

## 2. Experimental Condition Implementation Mapping

| Condition | Protocol Role | Implementation Mechanism | Input Requirements | Output Label |
| :--- | :--- | :--- | :--- | :--- |
| **C0** | Frozen Baseline | `Exp11CPipeline.load_frozen_baseline_record` | Existing on-disk `exp_11_metrics.json` | `FROZEN_STAGE1B_BASELINE` |
| **C1** | Autonomous Candidate | `Exp11CPipeline.prepare_c1_autonomous_trimap` | Native image array + working Otsu mask | `AUTONOMOUS_CANDIDATE` |
| **C2** | Human-Assisted Diagnostic | `Exp11CPipeline.prepare_c2_human_assisted_trimap` | Native image + human seed coordinates + $\mathcal{B}_{\text{core}}$ | `HUMAN_ASSISTED_DIAGNOSTIC` |

---

## 3. Strict Execution Boundaries

- **Gate 2C-2 Certified:** Code authored, syntax verified, and unit-tested on synthetic data.
- **Gate 3C & 4C Locked:** Image processing on actual sample cohort is strictly gated behind `allow_sample_execution: bool = True`. Invoking segmentation without authorization throws `PermissionError`.
