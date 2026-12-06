# Exp-11B: Controlled Trimap Initialization Test — Protocol Specification

**Document Version:** `2.0-FINAL`  
**Date:** 2026-11-22  
**Status:** Approved Scientific Specification (Reference Annotation Freeze Phase)  
**Parent Framework:** Stage 1B Final Protocol Specification & Clarification Amendment  
**Scope:** Controlled Comparative Evaluation of GrabCut Trimap Initialization on Pilot Cohort ($N=3$)

---

## 1. Executive Summary & Objective

The Gate 4 human evaluation of Exp-11 identified a critical diagnostic failure in **Sample 3 (Tomato late blight)**: the central necrotic lesion was completely excised from the foreground segmentation mask, leaving a large artificial hole. Root cause analysis revealed that:
1. Necrotic tissue exhibits negative or near-zero Excess Green ($\text{ExG} \le 0 < \tau_{\text{otsu}}$).
2. The morphological envelope prior ($r_{\text{env}} = 17\text{ px}$) failed to span the open leaf-margin gap.
3. The lesion was initialized as `cv2.GC_PR_BGD` (probable background), causing GrabCut's background Gaussian Mixture Model (GMM) to absorb necrotic color distributions.
4. Bounded hole infilling was topologically blocked because the lesion was 4-connected to the image boundary frame $\partial \Omega$ ($\in \mathcal{B}_{\text{ext}}$).

**Exp-11B** is a controlled comparative experiment designed to test whether modifying the initial GrabCut trimap—restricting `cv2.GC_BGD` to the outer 5% frame and initializing the interior as `cv2.GC_PR_FGD` (with central green seeds as `cv2.GC_FGD`)—recovers the necrotic disease tissue without causing catastrophic background leakage.

---

## 2. Experimental Design & Conditions

Exp-11B executes a pairwise within-subject comparative evaluation on exactly the three locked pilot images:

| Condition | Configuration Name | Outer 5% Border | Interior Non-Seed Canvas | Central Green Seeds | Downstream Cleanup |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **A** | **Exp-11 Control (Frozen)** | Adaptive based on Envelope & Otsu Prior | Adaptive `GC_PR_FGD` / `GC_PR_BGD` | `GC_FGD` | Stage 1B Locked $(8,4)$ Topology |
| **B** | **Candidate Trimap Test** | `cv2.GC_BGD` (Strict Border Frame) | `cv2.GC_PR_FGD` (Probable Foliage) | `cv2.GC_FGD` (Definite Seed) | Identical to Condition A |

### Invariant Execution Pipeline
All operations other than trimap initialization remain strictly identical between Condition A and Condition B:
- Working resolution scaling: $\min(W, H) = 512\text{ px}$.
- GrabCut iterations: 5 iterations.
- Digital topology: Foreground 8-connected, background 4-connected.
- Post-processing: Candidate bounded hole infilling ($A_{\text{hole}} \le 0.10 \cdot A_{\text{LCC}}$, $\text{enc} \ge 0.85$, boundary-detached) and small-noise removal ($A_{\text{noise}} < 100\text{ px}$).
- Output reporting: Dual-mask generation ($M_{\text{raw\_cut}}$ and $M_{\text{cleaned}}$).

---

## 3. Authorized Pilot Samples

No additional samples, dataset modifications, or substitutions are permitted:

1. **`sample_01_healthy_green`**: `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Apple leaf/20180511_090912-14gtw8a-e1526047952754.jpg` ($5312 \times 2988$, Apple Healthy Leaf on wooden bench).
2. **`sample_02_yellow_brown_lesions`**: `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Corn rust leaf/0796.39maizerust.jpg` ($287 \times 432$, Corn Rust Leaf with yellow/brown pustules).
3. **`sample_03_difficult_field_image`**: `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Tomato leaf late blight/110822-206-Tomato-blight.jpg` ($499 \times 750$, Tomato Late Blight with central necrotic lesion).

---

## 4. Methodological Clarifications & Protocol Standards

### 4.1 Fixed Deterministic Seeding
GrabCut's internal GMM clustering is non-deterministic if random initialization occurs. To ensure exact mathematical reproducibility:
- The OpenCV random number generator must be explicitly initialized prior to segmentation:
  ```python
  cv2.setRNGSeed(42)
  np.random.seed(42)
  ```
- Conditions A and B must execute under the identical deterministic seed policy.

### 4.2 Independent Reference Annotations & Boundary Disambiguation
Evaluation must never evaluate an algorithm against its own outputs. Independent reference annotations are prepared in `ml/experiments/evaluation/exp_11b_trimap_test/annotations/`:
- **Sample 3 Lesion Core ($\mathcal{L}_{\text{core}}$, 15,874 px):** Confident necrotic tissue.
- **Sample 3 Lesion Penumbra ($\mathcal{L}_{\text{penumbra}}$, 4,908 px):** Ambiguous boundary zone (5-pixel morphological dilation halo). Excluded from primary lesion retention rate to avoid edge-transition noise.
- **Sample 3 Background Core ($\mathcal{B}_{\text{core}}$, 3,729 px):** Confident soil/void gap on the left of the canopy.
- **Sample 1 Background Core ($\mathcal{B}_{\text{core}}$, 600,000 px):** Confident wooden table slats (Patches A & B).
- **Sample 2 Background Core ($\mathcal{B}_{\text{core}}$, 2,450 px):** Confident non-foliar right margin void.

### 4.3 Evaluation Metrics & Terminology

1. **Lesion Retention Rate (LRR):**
   $$\text{LRR} = \frac{|\mathcal{M}_{\text{cleaned}} \cap \mathcal{L}_{\text{core}}|}{|\mathcal{L}_{\text{core}}|}$$
   - *Target:* $\text{LRR} \ge 0.90$ (90% retention of confident necrotic core).

2. **Sampled Background False-Positive Rate (SB-FPR):**
   $$\text{SB-FPR} = \frac{|\mathcal{M}_{\text{cleaned}} \cap \mathcal{B}_{\text{core}}|}{|\mathcal{B}_{\text{core}}|}$$
   - *Target:* $\text{SB-FPR} \le 0.05$ ($\le 5\%$ false-positive leakage within confident background ROIs).

3. **Perimeter Attachment Ratio (PAR):**
   $$\text{PAR} = \frac{|\partial \mathcal{M} \cap \partial \Omega|}{|\partial \mathcal{M}|}$$
   - *Sanity-Check Rule:* A value of $\text{PAR} = 0$ is normal for centered objects that do not touch the image borders (e.g. Sample 1) and does not indicate failure if $\text{SB-FPR} \le 0.05$ and coverage criteria are met.

### 4.4 Border Foliage Audit & Three-Tier Handling Rules
The ratio of foliage inside the outer 5% frame determines the validity of candidate Condition B:
- **Tier 1 ($\le 5\%$ foliage):** Passes border audit automatically.
- **Tier 2 ($> 5\%$ and $\le 15\%$):** **Border Foliage Audit Flag**. Requires explicit reviewer approval before acceptance. (Sample 1 = 13.65%).
- **Tier 3 ($> 15\%$):** **Fails Candidate Trimap Boundary Rule**. Field images where real foliage naturally spans the canvas cannot accept a hardcoded border background without leaf amputation. (Sample 2 = 43.65%, Sample 3 = 69.56%).

### 4.5 Engineering Target vs. Scientific Finding
Condition B is an **engineering intervention test**, not a universal segmentation algorithm. If Condition B resolves Sample 3 lesion exclusion, it confirms that trimap GMM initialization was the primary failure mode. This scientific finding will directly guide the adaptive trimap architecture for Stage 2A.

---

## 5. Frozen Cryptographic Manifest

All evaluation reference annotations have been pre-computed and cryptographically locked in `annotation_manifest.json`:

| File Name | Size (Bytes) | SHA-256 Checksum |
| :--- | :---: | :--- |
| `annotation_metadata.json` | 4,229 | `75c480d1115429a078ddde55e0a15d212101b9255084d60586c95b6534ddaf3c` |
| `sample_01_annotation_preview.png` | 1,232,172 | `2f4830f22c385257fc9a9de6bb225d2eeb918e200e80ad1477bff4a3fe694e2c` |
| `sample_01_background_core.png` | 28,963 | `e1c91f0b9f8b7656422e95d0519a147e2092faa1acb6594c21eea9a5fa2731cd` |
| `sample_02_annotation_preview.png` | 788,332 | `8f530ebca95191ddd5b8e520e995c6a87e71c81f506347004f620b1a243c9b20` |
| `sample_02_background_core.png` | 911 | `6cab7e7b069a76278e9e9e3bc5a393adabbb9342a1224da684936640a69c945e` |
| `sample_03_annotation_preview.png` | 638,349 | `bca4deb51b07cb9423118b32dc9f98823aec0ec1dfaa8aeb0cde2d600276b255` |
| `sample_03_background_core.png` | 1,893 | `19726a7425e363743f7e5eb9b041980f4ffa21aaeb6dba9f223db2186fa243ba` |
| `sample_03_lesion_core.png` | 2,728 | `54f38b94b3ae3eaeb71eaee55bc7d8db383321bc7a8e4f02ff1be8912bd69993` |
| `sample_03_lesion_penumbra.png` | 3,446 | `ce34724f7a55008d502bafcb82af3128f9d2eeac38d22a10bfb5ac465ae1344a` |

---

## 6. Execution Authorization Gate

The preparation and freezing of reference annotations is complete. **Zero code modifications or segmentation execution have been performed.** Execution of Exp-11B requires explicit authorization of **Decision Gate 2B: Exp-11B Implementation & Dry-Run Execution**.
