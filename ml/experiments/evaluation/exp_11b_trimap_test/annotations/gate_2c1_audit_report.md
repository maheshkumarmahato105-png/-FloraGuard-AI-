# Exp-11C: Decision Gate 2C-1 Audit Report
## Human Visual Review & Reference Annotation Correction (Samples 1 & 2)

**Document ID:** `EXP-11C-GATE-2C1-AUDIT-001`  
**Date:** 2026-11-22  
**Status:** Complete — Gate 2C-1 Review & Correction Certified  
**Governing Protocol:** Frozen Revision 005 + Addenda 001, 002, and 003  
**Scope:** Sample 1 (Apple) and Sample 2 (Corn) Background Reference Annotations Only  
**Safeguards Maintained:** Zero code modifications, zero segmentation execution, zero GrabCut execution, zero checkpoint access, zero inference, zero dataset changes, and zero alteration of Sample 3 or original v1 artifacts.

---

## 1. Executive Summary

Under **Decision Gate 2C-1 authorization**, an independent human visual review of the reference evaluation annotations for **Sample 1 (Apple)** and **Sample 2 (Corn Rust)** was conducted against high-resolution native image data.

### Key Audit Findings & Actions
1. **Sample 1 (`sample_01_background_core.png`):** Visual inspection confirmed that the original v1 annotation ($600,000\text{ px}$) severely overlapped real apple foliage in two locations (2,189 pixels in Patch A and 23,572 pixels in Patch B, totaling **25,761 contaminated foliage pixels**). The annotation was corrected by relocating both patches into verified, clean wooden bench slats ($165,000\text{ px}$), establishing $89.1\text{ px}$ and $237.0\text{ px}$ clearance from nearest foliage.
2. **Sample 2 (`sample_02_background_core.png`):** Visual inspection confirmed that the original v1 annotation ($2,450\text{ px}$) overlapped the curved margin of the corn leaf blade (379 pixels with $\text{ExG} > 20$, **15.47% contamination**). The annotation was corrected by repositioning into a strictly non-foliar right-margin void ($200\text{ px}$), establishing $7.0\text{ px}$ minimum clearance. Formally classified as `LOCALIZED_BOUNDARY_MICRO_PROBE`.
3. **Artifact Preservation:** Original v1 masks and previews remain completely intact and untouched. Corrected annotations are saved as versioned v2 artifacts (`sample_01_background_core_v2.png`, `sample_02_background_core_v2.png`) alongside verification previews and updated cryptographic manifest `annotation_manifest_v2.json`.

---

## 2. Human Visual Review Record: Sample 1 (Apple Healthy Leaf)

### Image & Provenance Identity
- **Source File Path:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Apple leaf/20180511_090912-14gtw8a-e1526047952754.jpg`
- **Native Array Dimensions:** $H = 5312\text{ rows}, W = 2988\text{ columns}, C = 3\text{ channels}$
- **Subject Matter:** Fresh branch of green apple leaves positioned horizontally across a wooden picnic bench.
- **Original Annotation Artifact:** `sample_01_background_core.png` (600,000 px, SHA-256: `e1c91f0b9f8b7656422e95d0519a147e2092faa1acb6594c21eea9a5fa2731cd`).

### Visual Inspection & Contamination Diagnosis
- **Patch A ($y \in [2900, 3400), x \in [200, 800)$):** Visual review of the native image reveals that the lower tip of an apple leaf extends downwards into $y \in [2900, 3035), x \in [417, 799)$. The original rectangle clipped directly into this leaf tip, containing **2,189 green foliage pixels** ($\text{ExG} > 30$, $\max \text{ExG} = 199.0$).
- **Patch B ($y \in [4300, 4800), x \in [2100, 2700)$):** Visual review reveals that a drooping apple leaf cluster on the right branches into $y \in [4300, 4583), x \in [2100, 2247)$. The original rectangle clipped into this cluster, containing **23,572 green foliage pixels** ($\text{ExG} > 30$).
- **Reviewer Finding:** Original v1 annotation is **INVALID** due to foliage contamination ($25,761\text{ px}$).

### Visual Justification for Correction
Direct visual inspection identified two large, unobstructed wooden bench regions with substantial spatial clearance from any leaf structure:
1. **Corrected Patch A (Light Wood Slat):** $y \in [3300, 3600), x \in [50, 300)$ ($300 \times 250 = 75,000\text{ native pixels}$).
   - *Substrate:* Sunlit horizontal wooden board.
   - *Color Profile:* Mean BGR: $[155.4, 184.1, 233.9]$ (Light tan wood).
   - *Optical Diagnostics:* Mean $\text{ExG} = -21.21$, $\min = -34.0$, $\max = 1.0$. Exactly **0 pixels** with $\text{ExG} > 10$.
   - *Spatial Clearance:* Minimum Euclidean distance to nearest foliage ($\text{ExG} > 15$) is **$89.1\text{ pixels}$**.
2. **Corrected Patch B (Dark Wood Slat / Shadow):** $y \in [4850, 5150), x \in [2250, 2550)$ ($300 \times 300 = 90,000\text{ native pixels}$).
   - *Substrate:* Lower shaded wooden table slat.
   - *Color Profile:* Mean BGR: $[83.3, 73.0, 76.9]$ (Dark wood shadow).
   - *Optical Diagnostics:* Mean $\text{ExG} = -14.13$, $\min = -50.0$, $\max = 0.0$. Exactly **0 pixels** with $\text{ExG} > 0$.
   - *Spatial Clearance:* Minimum Euclidean distance to nearest foliage ($\text{ExG} > 15$) is **$237.0\text{ pixels}$**.

### Versioned Artifact & Reviewer Decision
- **Corrected Artifact:** `sample_01_background_core_v2.png` ($165,000\text{ px}$).
- **SHA-256:** `9db35681075b6cf79c3f836c524a8e36ee9d6d6f25a72fa7a3c99182a844594c`.
- **Reviewer Decision:** **PASS (Corrected & Validated)**.

---

## 3. Human Visual Review Record: Sample 2 (Corn Rust Leaf)

### Image & Provenance Identity
- **Source File Path:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Corn rust leaf/0796.39maizerust.jpg`
- **Native Array Dimensions:** $H = 287\text{ rows}, W = 432\text{ columns}, C = 3\text{ channels}$
- **Subject Matter:** Field macro close-up of a corn leaf heavily infected with rust pustules.
- **Original Annotation Artifact:** `sample_02_background_core.png` (2,450 px, SHA-256: `6cab7e7b069a76278e9e9e3bc5a393adabbb9342a1224da684936640a69c945e`).

### Visual Inspection & Contamination Diagnosis
- **Original ROI ($y \in [25, 95), x \in [375, 410)$):** Visual inspection of the native image reveals that the corn leaf blade curves diagonally through columns $x = 375\text{--}410$. The left half of the original rectangular box cut directly into the live green leaf margin, encompassing **379 pixels with $\text{ExG} > 20$** (15.47% contamination).
- **Reviewer Finding:** Original v1 annotation is **INVALID** due to leaf blade overlap.

### Visual Justification for Correction
Direct visual inspection at high magnification identified a small, dark void on the right margin where the curved leaf blade pulls away from the image frame:
- **Corrected ROI (Right-Margin Void):** $y \in [45, 65), x \in [388, 398)$ ($20 \times 10 = 200\text{ native pixels}$).
  - *Substrate:* Dark out-of-focus background void / soil gap outside the leaf blade margin.
  - *Color Profile:* Mean BGR: $[41.8, 43.7, 41.7]$ (neutral dark void).
  - *Optical Diagnostics:* Mean $\text{ExG} = 3.85$, $\min = 3.0$, $\max = 7.0$. Exactly **0 pixels** with $\text{ExG} > 10$ and **0 pixels** with $\text{ExG} > 20$.
  - *Spatial Clearance:* Minimum Euclidean distance to green leaf blade ($\text{ExG} > 25$) is **$7.0\text{ pixels}$**; mean clearance is **$12.4\text{ pixels}$**.

### Protocol Classification & Sensitivity Disclosure
- **Mandatory Classification:** `LOCALIZED_BOUNDARY_MICRO_PROBE`.
- **Sensitivity Disclosure:** Because $|\mathcal{B}_{\text{core\_v2}}| = 200\text{ px}$, $5\%$ leakage represents exactly **$10\text{ pixels}$**. In accordance with the frozen protocol, this ROI is strictly descriptive for Sample 2 and cannot independently fail overall segmentation feasibility.
- **Versioned Artifact:** `sample_02_background_core_v2.png` ($200\text{ px}$).
- **SHA-256:** `eaea42b7c11ad5f071fd3d563cd6f9f9214e698fd59c332f235820a24c4a2cd2`.
- **Reviewer Decision:** **PASS (Corrected & Validated as Micro-Probe)**.

---

## 4. Original-to-Corrected Annotation Comparison

| Sample ID | Annotation Entity | Original v1 Coordinates (Half-Open) | Original v1 Pixel Count | Contamination in v1 | Corrected v2 Coordinates (Half-Open) | Corrected v2 Pixel Count | Purity & Clearance in v2 | Reviewer Disposition |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sample_01`** (Apple) | Background Core ($\mathcal{B}_{\text{core}}$) | Patch A: $[200, 800) \times [2900, 3400)$<br>Patch B: $[2100, 2700) \times [4300, 4800)$ | 600,000 px | **25,761 leaf px** ($4.29\%$) | **Patch A:** $[50, 300) \times [3300, 3600)$<br>**Patch B:** $[2250, 2550) \times [4850, 5150)$ | **165,000 px** | **0 leaf pixels**<br>Clearance: $89.1\text{ px}$ / $237.0\text{ px}$ | **PASS** (Corrected) |
| **`sample_02`** (Corn) | Background Core ($\mathcal{B}_{\text{core}}$) | $[375, 410) \times [25, 95)$ | 2,450 px | **379 leaf px** ($15.47\%$) | $[388, 398) \times [45, 65)$ | **200 px** | **0 leaf pixels**<br>Clearance: $7.0\text{ px}$ min | **PASS** (Micro-Probe) |

---

## 5. Cryptographic Integrity & Versioning Manifest

All files in `ml/experiments/evaluation/exp_11b_trimap_test/annotations/` have been verified and indexed in [annotation_manifest_v2.json](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_11b_trimap_test/annotations/annotation_manifest_v2.json):

| Artifact File Name | Version Status | Size (Bytes) | SHA-256 Checksum | Integrity Status |
| :--- | :---: | :---: | :--- | :---: |
| `sample_01_background_core.png` | Original v1 (Contaminated) | 28,963 | `e1c91f0b9f8b7656422e95d0519a147e2092faa1acb6594c21eea9a5fa2731cd` | **PRESERVED** |
| `sample_01_background_core_v2.png` | **Corrected v2 (Clean)** | **27,246** | `9db35681075b6cf79c3f836c524a8e36ee9d6d6f25a72fa7a3c99182a844594c` | **VERIFIED** |
| `sample_01_annotation_preview.png` | Original v1 Preview | 1,232,172 | `2f4830f22c385257fc9a9de6bb225d2eeb918e200e80ad1477bff4a3fe694e2c` | **PRESERVED** |
| `sample_01_annotation_preview_v2.png` | **Corrected v2 Preview** | **1,211,826** | `115876bde2e815240f08a8d8245e60f81d41c28de8c4bf98e1749011af8c52a6` | **VERIFIED** |
| `sample_02_background_core.png` | Original v1 (Contaminated) | 911 | `6cab7e7b069a76278e9e9e3bc5a393adabbb9342a1224da684936640a69c945e` | **PRESERVED** |
| `sample_02_background_core_v2.png` | **Corrected v2 (Clean)** | **725** | `eaea42b7c11ad5f071fd3d563cd6f9f9214e698fd59c332f235820a24c4a2cd2` | **VERIFIED** |
| `sample_02_annotation_preview.png` | Original v1 Preview | 788,332 | `8f530ebca95191ddd5b8e520e995c6a87e71c81f506347004f620b1a243c9b20` | **PRESERVED** |
| `sample_02_annotation_preview_v2.png` | **Corrected v2 Preview** | **785,571** | `c53111c8a2238ce3e8acffe8686ce6c31aaebdd25e4386351be96fe6a7dda427` | **VERIFIED** |
| `sample_03_background_core.png` | Frozen Reference (Clean) | 1,893 | `19726a7425e363743f7e5eb9b041980f4ffa21aaeb6dba9f223db2186fa243ba` | **PRESERVED** |
| `sample_03_lesion_core.png` | Frozen Reference (Clean) | 2,728 | `54f38b94b3ae3eaeb71eaee55bc7d8db383321bc7a8e4f02ff1be8912bd69993` | **PRESERVED** |
| `sample_03_lesion_penumbra.png` | Frozen Reference (Clean) | 3,446 | `ce34724f7a55008d502bafcb82af3128f9d2eeac38d22a10bfb5ac465ae1344a` | **PRESERVED** |
| `sample_03_annotation_preview.png` | Frozen Preview | 638,349 | `bca4deb51b07cb9423118b32dc9f98823aec0ec1dfaa8aeb0cde2d600276b255` | **PRESERVED** |

---

## 6. Revalidation Against Protocol Constraints (Rev005 + Addenda 001–003)

1. **Native Coordinate Authority:** All coordinates $[x_1, x_2) \times [y_1, y_2)$ are half-open, integer-bounded, and validated directly on native arrays.
2. **Purity Verification:** Corrected ROIs have exactly zero pixels overlapping foliage.
3. **No Automatic Morphological Resizing:** Masks were defined strictly via direct human coordinate selection. No automated erosion, dilation, or auto-adjustment was applied.
4. **Data Independence Preserved:** These corrected annotations serve solely as evaluation ground truth. They are strictly prohibited from being used as segmentation trimap inputs.

---

## 7. Gate 2C-1 Final Disposition

| Sample ID | Evaluation Reference Role | Review Decision | Final Audit Status |
| :--- | :--- | :---: | :---: |
| **`sample_01`** (Apple) | Background Core ($\mathcal{B}_{\text{core\_v2}}$, $165,000\text{ px}$) | **PASS** | **APPROVED FOR GATE 2C-1** |
| **`sample_02`** (Corn Rust) | Background Core ($\mathcal{B}_{\text{core\_v2}}$, $200\text{ px}$ Micro-Probe) | **PASS** | **APPROVED FOR GATE 2C-1** |

**Gate 2C-1 Completion Status:** **PASSED & COMPLETE**.

---

## 8. Governance Enforcement

In accordance with strict project controls, completion of Gate 2C-1 **does not authorize** subsequent operations:
- **Decision Gate 2C-2 (Exp-11C Script Implementation):** **LOCKED**.
- **Decision Gate 3C (Dry-Run Execution on 3 Pilot Samples):** **LOCKED**.
- **Decision Gate 4C (Comparative Visual Review & Stage 2A Handoff):** **LOCKED**.

*Awaiting explicit authorization to proceed to Decision Gate 2C-2.*