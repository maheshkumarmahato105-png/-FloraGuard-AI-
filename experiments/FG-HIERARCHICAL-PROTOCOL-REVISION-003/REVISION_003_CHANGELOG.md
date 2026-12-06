# REVISION 003 CHANGELOG: Protocol v1.2 to v1.3

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-003`  
**Target Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-003/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_3.md`  
**Source Baseline:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-002/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_2.md`  
**Changelog Version:** 3.0.0  
**Date:** 2026-11-25  

---

## 1. Executive Summary of Revision 003

Directive `FG-HIERARCHICAL-PROTOCOL-REVISION-003` addresses independent audit findings C11 through C24. It eliminates circular pipeline dependencies, corrects teacher BatchNorm freezing semantics, establishes an exhaustive conflict resolution truth table, protects Gate C against rejection gaming, defines deterministic sample rotation, mandates complete quarantine of multi-label duplicate groups, details class weighting populations, reconciles OOD benchmark taxonomies and category thresholds, corrects output terminology, and grounds unsupported condition handling in physical model capability.

---

## 2. Summary of Key Architectural & Methodological Reconciliations

| Focus Area | Protocol v1.2.0 Specification | Defect Identified in Audit | Protocol v1.3.0 Specification | Justification & Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 Energy Scoring (C11)** | Listed "Energy OOD Pre-filter" in Stage 1 input pre-filter. | Free energy $E(x)$ is computed from disease logits $\tilde{z}$, requiring backbone and classification heads. Circular pipeline ordering. | Energy scoring **removed from Stage 1 entirely**. Placed strictly in Stage 5 after backbone, species head, and disease head execution. | Eliminates computational impossibility; restores sequential pipeline integrity. |
| **Teacher BatchNorm Freezing (C12)** | Allowed `track_running_stats = False` as a freezing mechanism. | In PyTorch, setting `track_running_stats = False` forces BatchNorm to calculate batch statistics without updating running stats if not in eval mode. | Mandated `teacher.eval()`. Explicitly **prohibited** `track_running_stats = False`. Enforced frozen parameter gradients. | Ensures teacher features are evaluated strictly using frozen running statistics. |
| **Exhaustive Conflict Resolution (C13)** | Defined only agreement (Case 1) and mild disagreement (Case 2). | Unmapped permutations (e.g. low species confidence with moderate conflict, or margin failure) were undefined. | Constructed **Exhaustive Truth Table** covering all permutations. Mandated that any disagreement failing mild criteria **fails closed**. | Closes all undefined execution pathways in conflict triage. |
| **Rejection Bias in Gate C (C14)** | Evaluated selective accuracy and cross-species error on accepted images only. | A candidate model could game metrics by rejecting $95\%$ of field images, reporting high accuracy on a tiny fraction. | Added **Minimum Coverage ($\ge 25.0\%$)**, **Minimum Selective Accuracy ($\ge 50.0\%$)**, and **Population Cross-Species Error ($\le 5.0\%$)**. | Eliminates selective rejection gaming; enforces real-world diagnostic utility. |
| **Deterministic Sampling Rotation (C15)** | Vaguely noted 14 omitted PV samples per epoch are "rotated in subsequent epochs". | Undefined rotation mechanism risked non-uniform sample representation and non-reproducibility. | Formulated **Deterministic Circular Rotation**: $\text{offset}_e = (e \times 37,830) \pmod{37,844}$ on seed-42 permutation $\pi$. | Guarantees exact uniform sampling frequency across epochs. |
| **Multi-Label Duplicate Conflicts (C16)** | Stated multi-label duplicate groups are "quarantined from validation". | Left training disposition undefined; allowing them into train would inject contradictory label noise. | Mandated **Complete Quarantine from BOTH train and validation partitions** ($m_{\text{species}} = 0, m_{\text{disease}} = 0, m_{\text{distill}} = 0$). | Prevents contradictory annotations from poisoning training or validation. |
| **Exact Class Weight Populations (C17)** | Generalized formula with undefined sample counts $N_s$ and $N_c$. | Did not specify exact active sample counts per class or zero-count behavior. | Provided **Exact Sample Counts** for all 14 species ($N_{\text{species}} = 40,162$) and disease pool ($N_{\text{disease}} = 39,148$). Defined $w_k = 0.0$ for zero-count classes. | Ensures reproducible, closed class weighting without NaN or division by zero. |
| **Synthetic OOD Criteria (C18)** | Conflated synthetic test fixtures with natural OOD evaluation benchmark. | Benchmark composition contained natural photos, while Gate E text cited "synthetic non-plants". | Disambiguated unit-test fixtures (`test_images/`, $N=16$) from the natural 500-image evaluation benchmark. | Establishes precise, verifiable criteria for each dataset. |
| **Positive Retention Isolation (C19)** | Single retention set ($N=500$) risked data reuse between calibration and evaluation. | Using the same validation leaves for threshold tuning and final evaluation causes tuning leakage. | Split into: (1) **Calibration Retention Set ($N=200$)**, (2) **Evaluation Retention Set ($N=500$)**. Strictly disjoint. | Prevents threshold calibration leakage into Gate E safety evaluation. |
| **OOD Taxonomy & Annotations (C20)** | High-level category labels without inclusion/exclusion criteria. | Lacked annotation guidelines, risking ambiguous or subjective sample curation. | Defined **Explicit Inclusion & Exclusion Rules** for all 4 OOD categories. | Ensures standardized, reproducible curation of future benchmark datasets. |
| **Category-Wise OOD Metrics (C21)** | Evaluated single overall $\text{FPR}_{95} \le 10.0\%$. | An overall aggregate metric can mask category collapse (e.g. 0% FPR on blur, 40% on green turf). | Required category-wise reporting: $\text{FPR}_{95}^{\text{structural}} \le 5\%$, $\text{FPR}_{95}^{\text{organic}} \le 10\%$, $\text{FPR}_{95}^{\text{botanical}} \le 15\%$, $\text{FPR}_{95}^{\text{degeneracy}} \le 5\%$. | Guarantees robust out-of-distribution rejection across all distractor types. |
| **OOD Count Consistency (C22)** | Potential narrative count drift across sections. | Minor wording inconsistencies between text and Gate E table. | Reconciled counts consistently: Evaluation Benchmark $= 500$ ($150+100+150+100$), Calibration $= 200$ ($50+50+50+50$). | Guarantees internal mathematical consistency throughout the document. |
| **Output Terminology (C23)** | Referred to output as `VERIFIED_PLANT_DIAGNOSIS`. | A convolutional neural network outputs a statistical hypothesis, not a clinical verification. | Replaced with `CANDIDATE_DISEASE_PREDICTION` or `HIGH_CONFIDENCE_DISEASE_PREDICTION`. | Aligns model claims with actual phytopathological and scientific reality. |
| **Unsupported Pathology (C24)** | Claimed "prior sets logits to $-\infty$ for unsupported conditions". | 38-class Softmax cannot set logits to $-\infty$ for an unmodeled 39th class. | Replaced with **Evidence-Based Energy & Margin Detection**: flags unsupported conditions via high energy / low margin. | Eliminates fictitious open-world classification claims. |

---

## 3. Itemized Section-by-Section Diff Log

### Section 3.1: Stage 1 Botanical Pre-Filter (C11)
- **Change:** Removed all references to free energy scoring $E(x)$ from Stage 1 text and diagrams.
- **Justification:** Free energy requires conditioned logits from Stage 4. Stage 1 is restricted strictly to input-level pixel heuristics (HSV vegetation coverage and Laplacian edge variance).

### Section 3.2: Stage 2 Shared Backbone & BatchNorm Freezing (C12)
- **Change:** Specified that the teacher model must be set strictly to evaluation mode (`teacher.eval()`). Explicitly prohibited setting `track_running_stats = False`.
- **Justification:** In PyTorch, setting `track_running_stats = False` causes BatchNorm to calculate batch statistics without updating running stats if not in eval mode, destabilizing feature distillation.

### Section 3.4: Dual-Candidate Evaluation & Truth Table (C13, C23)
- **Change:** Constructed an exhaustive 7-row truth table covering all permutations of agreement, conflict margin, species confidence, and free energy.
- **Justification:** Guarantees that any disagreement failing mild criteria fails closed to `SPECIES_PATHOLOGY_CONFLICT` or `UNCERTAIN_SPECIES`.

### Section 3.5: Stage 5 Uncertainty & Unsupported Conditions (C23, C24)
- **Change:** Replaced `VERIFIED_PLANT_DIAGNOSIS` with `CANDIDATE_DISEASE_PREDICTION`. Replaced fictitious $-\infty$ logit claims with an evidence-based out-of-distribution formulation emitting `UNCERTAIN_PATHOLOGY_POSSIBLE_UNSUPPORTED`.
- **Justification:** Accurately reflects 38-class closed-world classifier mechanics.

### Section 4: Loss Formulation & Class Weighting (C17)
- **Change:** Documented exact sample populations for the species-supervised pool ($N_{\text{species}} = 40,162$) across all 14 species, and the disease-supervised pool ($N_{\text{disease}} = 39,148$). Defined zero-count class handling ($w_k = 0.0$).
- **Justification:** Ensures mathematically closed, reproducible effective number weighting without undefined terms.

### Section 5: Operational Sampling & Circular Rotation (C15)
- **Change:** Defined deterministic circular pointer rotation formula $\text{offset}_e = (e \times 37,830) \pmod{37,844}$ for the 14 omitted PlantVillage images across epochs.
- **Justification:** Guarantees exact uniform sampling frequency across all training images.

### Section 6: Group-Aware Partitioning & Multi-Label Conflicts (C16)
- **Change:** Mandated complete quarantine of multi-label duplicate groups from both training and validation partitions.
- **Justification:** Prevents contradictory annotations from corrupting model training or validation.

### Section 7: OOD Validation Architecture & Taxonomy (C18, C19, C20, C21, C22)
- **Change:** Separated positive in-distribution retention into Calibration ($N=200$) and Evaluation ($N=500$) sets. Defined category-wise inclusion/exclusion criteria. Established category-specific false-positive thresholds. Disambiguated unit-test fixtures from natural benchmark images.
- **Justification:** Guarantees rigorous, leakage-free out-of-distribution evaluation.

### Section 8: Metric Formulations & Rejection Bias Protection (C14)
- **Change:** Added minimum coverage ($\ge 25.0\%$), minimum selective accuracy ($\ge 50.0\%$), and population cross-species error ($\le 5.0\%$) to Gate C.
- **Justification:** Eliminates selective rejection bias and ensures field diagnostic utility.

### Section 9: Comprehensive Promotion Gates Table (C14, C18, C21, C22)
- **Change:** Updated Gates A–F table with reconciled metrics, category-wise thresholds, and explicit blocker statuses.
- **Justification:** Provides an unambiguous, auditable gate specification.
