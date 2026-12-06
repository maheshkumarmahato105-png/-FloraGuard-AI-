# Exp-11C: Controlled Pilot Execution Report (Decision Gate 3C)

- **Document ID:** `EXP-11C-GATE-3C-EXECUTION-REPORT-001`
- **Execution Timestamp (UTC):** `2026-11-22T08:28:33Z`
- **Governing Protocol:** `Frozen Revision 005 + Addenda 001, 002, 003`
- **Authorization:** Decision Gate 3C ONLY (Gate 4C STRICTLY LOCKED)
- **Pilot Cohort:** Exactly 3 approved samples (`sample_01`, `sample_02`, `sample_03`)
- **Execution Engine:** `.venv_exp11c` (Python 3.11.18 x64, OpenCV 4.10.0.84 single-threaded, NumPy 1.26.4)

---

## 1. Executive Summary & Condition Matrix

| Sample ID | Sample Description | C0: Frozen Baseline | C1: Autonomous Candidate | C2: Human-Assisted Diagnostic |
| :--- | :--- | :---: | :---: | :---: |
| `sample_01_healthy_green` | Apple Leaf (Single Green Leaf) | **COMPLETED**<br>Cov: 36.78% | **COMPLETED**<br>Cov: 72.92%<br>SB-FPR: 0.00% | **HALTED**<br>`EVALUATION_INVALID_SEED_CONTAMINATION` |
| `sample_02_yellow_brown_lesions` | Corn Rust Leaf (Brown/Yellow Pustules) | **COMPLETED**<br>Cov: 43.31% | **HALTED**<br>`TRIMAP_SAFE_BG_UNAVAILABLE` | **HALTED**<br>`EVALUATION_INVALID_SEED_CONTAMINATION`<br>*(Exploratory Micro-Probe run)* |
| `sample_03_difficult_field_image` | Tomato Late Blight (Complex Field Foliage) | **COMPLETED**<br>Cov: 31.78% | **HALTED**<br>`TRIMAP_SAFE_BG_UNAVAILABLE` | **HALTED**<br>`EVALUATION_INVALID_SEED_CONTAMINATION` |

---

## 2. Detailed Sample-by-Sample Analysis

### sample_01_healthy_green: Apple Leaf (Single Green Leaf)
- **Source Image:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Apple leaf/20180511_090912-14gtw8a-e1526047952754.jpg`
- **Native Dimensions:** 2988 × 5312 px
- **Working Dimensions:** 288 × 512 px (Scale: 0.0964)

#### Condition C0 (Frozen Stage 1B Baseline)
- **Status:** `COMPLETED`
- **Provenance:** `ml/experiments/evaluation/exp_11_dry_run_test/dry_run_summary.json`
- **Baseline Coverage:** 36.78%
- **Largest Component Ratio:** 1.0
- **Hole Infilled Count:** 0

#### Condition C1 (Autonomous Foliage-Aware Candidate)
- **Status:** **`COMPLETED`** (Execution time: 0.612s)
- **Coverage:** 72.92% (Native fg area: 11574479 px)
- **Substrate-Background False Positive Rate (SB-FPR):** **0.00%** (Leakage pixels: 0 / 165000)
- **Perimeter Attachment Ratio (PAR):** **0.0009** (Near zero boundary contact)
- **Largest Component Dominance (LCC Ratio):** 0.9906
- **Digital Topology Infilling:** Infilled 1 holes (559 px), infilled-to-LCC ratio = 0.0053
- **Structural Screening:** `PASS` (Passed: True, Flags: ['FLAG_SUBSTANTIAL_SECONDARY_COMPONENTS'])
- **Generated Visual Artifacts:**
  - 4-Panel Comparison Tile: [sample_01_healthy_green_c1_comparison_tile.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_01_healthy_green_c1_comparison_tile.png)
  - Cleaned Native Mask: [sample_01_healthy_green_c1_cleaned_mask.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_01_healthy_green_c1_cleaned_mask.png)
  - Yellow Boundary Overlay: [sample_01_healthy_green_c1_overlay.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_01_healthy_green_c1_overlay.png)
  - Neutral Gray Suppression: [sample_01_healthy_green_c1_suppressed.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_01_healthy_green_c1_suppressed.png)

#### Condition C2 (Human-Assisted Diagnostic)
- **Status:** **`HALTED`**
- **Formal Tag:** `HUMAN_ASSISTED_DIAGNOSTIC`
- **Halt Code:** `EVALUATION_INVALID_SEED_CONTAMINATION`
- **Diagnostic Explanation:** Tested against approved evaluation reference $B_{\text{core}}$. The protocol assertion `Overlap(S_seed, B_core) == 0` halts execution with `EVALUATION_INVALID_SEED_CONTAMINATION` to enforce mathematical data independence between segmentation seeds and ground truth.
- **Native Seed Area:** 165000 native pixels
- **Audit Visual Artifact:** [sample_01_healthy_green_c2_seed_audit.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_01_healthy_green_c2_seed_audit.png)

### sample_02_yellow_brown_lesions: Corn Rust Leaf (Brown/Yellow Pustules)
- **Source Image:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Corn rust leaf/0796.39maizerust.jpg`
- **Native Dimensions:** 432 × 287 px
- **Working Dimensions:** 512 × 340 px (Scale: 1.1852)

#### Condition C0 (Frozen Stage 1B Baseline)
- **Status:** `COMPLETED`
- **Provenance:** `ml/experiments/evaluation/exp_11_dry_run_test/dry_run_summary.json`
- **Baseline Coverage:** 43.31%
- **Largest Component Ratio:** 1.0
- **Hole Infilled Count:** 0

#### Condition C1 (Autonomous Foliage-Aware Candidate)
- **Status:** **`HALTED`**
- **Formal Halt Code:** `TRIMAP_SAFE_BG_UNAVAILABLE`
- **Border Screening Tier:** `Tier 3 (> 15%)`
- **Border Foliage Ratio:** `45.42%` (> 15% threshold)
- **Scientific Justification:** Autonomous candidate generation safely halted because foliage intersects >15% of the outer margin, preventing erroneous background seed placement on leaf tissue.
- **Audit Visual Artifact:** [sample_02_yellow_brown_lesions_c1_border_audit.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_02_yellow_brown_lesions_c1_border_audit.png)

#### Condition C2 (Human-Assisted Diagnostic)
- **Status:** **`HALTED`**
- **Formal Tag:** `HUMAN_ASSISTED_DIAGNOSTIC`
- **Halt Code:** `EVALUATION_INVALID_SEED_CONTAMINATION`
- **Diagnostic Explanation:** Tested against approved evaluation reference $B_{\text{core}}$. The protocol assertion `Overlap(S_seed, B_core) == 0` halts execution with `EVALUATION_INVALID_SEED_CONTAMINATION` to enforce mathematical data independence between segmentation seeds and ground truth.
- **Native Seed Area:** 200 native pixels
- **Audit Visual Artifact:** [sample_02_yellow_brown_lesions_c2_seed_audit.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_02_yellow_brown_lesions_c2_seed_audit.png)
- **Exploratory Micro-Probe Sub-Run (Without Reference Decoupling Check):**
  - Execution Status: `COMPLETED_EXPLORATORY`
  - Working Seed Area: 288 working px (0.165% of canvas, within [50, 500] px bounds)
  - Resulting Foreground Coverage: **96.92%**
  - Structural Screening Verdict: **FAILED** (`COVERAGE_TOO_HIGH (>80.0%)`)
  - Scientific Takeaway: With only a localized right-margin micro-seed on a close-up corn leaf, GrabCut expanded to capture 96.92% of the canvas, which was correctly rejected by the structural screening rules.
  - Exploratory Tile: [sample_02_yellow_brown_lesions_c2_exploratory_tile.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_02_yellow_brown_lesions_c2_exploratory_tile.png)

### sample_03_difficult_field_image: Tomato Late Blight (Complex Field Foliage)
- **Source Image:** `ml/data/raw/plantdoc/PlantDoc-Dataset/test/Tomato leaf late blight/110822-206-Tomato-blight.jpg`
- **Native Dimensions:** 750 × 499 px
- **Working Dimensions:** 512 × 341 px (Scale: 0.6827)

#### Condition C0 (Frozen Stage 1B Baseline)
- **Status:** `COMPLETED`
- **Provenance:** `ml/experiments/evaluation/exp_11_dry_run_test/dry_run_summary.json`
- **Baseline Coverage:** 31.78%
- **Largest Component Ratio:** 1.0
- **Hole Infilled Count:** 0

#### Condition C1 (Autonomous Foliage-Aware Candidate)
- **Status:** **`HALTED`**
- **Formal Halt Code:** `TRIMAP_SAFE_BG_UNAVAILABLE`
- **Border Screening Tier:** `Tier 3 (> 15%)`
- **Border Foliage Ratio:** `63.13%` (> 15% threshold)
- **Scientific Justification:** Autonomous candidate generation safely halted because foliage intersects >15% of the outer margin, preventing erroneous background seed placement on leaf tissue.
- **Audit Visual Artifact:** [sample_03_difficult_field_image_c1_border_audit.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_03_difficult_field_image_c1_border_audit.png)

#### Condition C2 (Human-Assisted Diagnostic)
- **Status:** **`HALTED`**
- **Formal Tag:** `HUMAN_ASSISTED_DIAGNOSTIC`
- **Halt Code:** `EVALUATION_INVALID_SEED_CONTAMINATION`
- **Diagnostic Explanation:** Tested against approved evaluation reference $B_{\text{core}}$. The protocol assertion `Overlap(S_seed, B_core) == 0` halts execution with `EVALUATION_INVALID_SEED_CONTAMINATION` to enforce mathematical data independence between segmentation seeds and ground truth.
- **Native Seed Area:** 7371 native pixels
- **Audit Visual Artifact:** [sample_03_difficult_field_image_c2_seed_audit.png](ml/experiments/evaluation/exp_11c_foliage_aware_trimap/outputs\sample_03_difficult_field_image_c2_seed_audit.png)

---

## 3. Cryptographic Output Inventory

| Artifact Filename | File Type | Size (Bytes) | SHA-256 Checksum |
| :--- | :---: | :---: | :--- |
| `exp_11c_execution_summary.json` | `JSON` | 15,049 | `a24b6b8cdfdc6fdd1ea6c3743db114d8933f395c213517711a8b4926b151f3ee` |
| `sample_01_healthy_green_c1_cleaned_mask.png` | `PNG` | 43,288 | `df4a8d50a4153e09fbbc2f1ff1ecf15f449f5fdbaa0eae203e94a3f25a658447` |
| `sample_01_healthy_green_c1_comparison_tile.png` | `PNG` | 226,041 | `615d493fee4e1387941bce8f55563d6c4cab3bf168fa14e7ca04234a46aee6d3` |
| `sample_01_healthy_green_c1_overlay.png` | `PNG` | 19,608,317 | `3e1b6f8877dd73c542f20a08cd23020a05870d768531e2927f75be7978ba220d` |
| `sample_01_healthy_green_c1_raw_cut_mask.png` | `PNG` | 2,612 | `3936e65b7f90fe7f3f74cd1d83c6f513e44a6d1d45c03f11a1ed14d74d6d5cbf` |
| `sample_01_healthy_green_c1_suppressed.png` | `PNG` | 15,444,575 | `758efe5783a718630cc63c959aa182a788de3768f8b1db8efe948f08747249c5` |
| `sample_01_healthy_green_c1_trimap.png` | `PNG` | 7,341 | `c0b4bfbf94c3f5543c55cebc6652bcc2fa2f2730b328563e35e6f75fb256ff5a` |
| `sample_01_healthy_green_c2_seed_audit.png` | `PNG` | 886,662 | `0e924923c4d9845f29e814a6927262ab8be7fde4894dab73c93266e02416b3b8` |
| `sample_02_yellow_brown_lesions_c1_border_audit.png` | `PNG` | 308,201 | `91386e982d81acd14a734653e77b4c4ca10064c07d063e6438cdb33c4caff0e0` |
| `sample_02_yellow_brown_lesions_c2_exploratory_suppressed.png` | `PNG` | 249,329 | `f38b43435f19f2f069c2ac67857041bc4e371ddc84a97f79ec6b5b61c806c9b7` |
| `sample_02_yellow_brown_lesions_c2_exploratory_tile.png` | `PNG` | 319,070 | `992e54967a4872f62c638b15e78f2cc8533b42a7f98d4ae69bc8ecfac9fc481d` |
| `sample_02_yellow_brown_lesions_c2_seed_audit.png` | `PNG` | 262,870 | `5bce9e0738c36b74284283e7e8334798539421415372d5cfc1c2ec20d3ae2e02` |
| `sample_03_difficult_field_image_c1_border_audit.png` | `PNG` | 275,755 | `386f21550877bd81a93c19dfcf6995c1f6daeedc18b935e35a34ffb1af192782` |
| `sample_03_difficult_field_image_c2_seed_audit.png` | `PNG` | 615,458 | `22a12fbd2b55f6f373feab689a1c1d727fc9291685a743885429a314a8d28d08` |

---

## 4. Governance & Gate 4C Boundary Enforcement

- **Decision Gate 3C Status:** **EXECUTED & CLOSED**.
- **Decision Gate 4C Status:** **STRICTLY LOCKED**.
- **Scope Boundary:** Exactly 3 pilot samples were processed under Gate 3C authorization.
- **Zero Mutation Invariant:** Zero checkpoints accessed, zero dataset modifications, zero model inference, zero protocol alterations.

*Awaiting human review of visual tiles and explicit authorization before Gate 4C.*