# REVISION 002 CHANGELOG: Protocol v1.1 to v1.2

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-002`  
**Target Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-002/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_2.md`  
**Source Baseline:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-001/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_1.md`  
**Changelog Version:** 2.0.0  
**Date:** 2026-11-25  

---

## 1. Executive Summary of Revision 002

Directive `FG-HIERARCHICAL-PROTOCOL-REVISION-002` implements ten targeted, rigorous corrections (C01–C10) to eliminate residual ambiguities, replace unvalidated heuristic assumptions, establish concrete gradient pathways, define deterministic group-aware partitioning, and verify all baseline metrics against physical artifacts on disk.

Protocol v1.2.0-FINAL-DESIGN establishes a complete, mathematically closed, and scientifically defensible protocol specification while maintaining strictly read-only execution boundaries.

---

## 2. Summary of Key Mathematical & Architectural Reconciliations

| Focus Area | Protocol v1.1.0 Specification | Defect Identified in Review | Protocol v1.2.0 Specification | Justification & Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Cascading Error Mechanism (C01)** | Assumed threshold $\max P(s \mid x) < 0.60$ prevents cascading errors. | Confidently wrong species predictions ($P \ge 0.60$) still zero true disease candidates via $-16.1$ logit penalty. | Implemented **Dual-Candidate Evaluation**: compares unconditioned $\hat{y}_{\text{uncond}}$ and conditioned $\hat{y}_{\text{cond}}$. Evaluates conflict margin $\Delta_{\text{conflict}}$. Quarantines when severe conflict occurs. | Prevents silent error cascades without falsely claiming complete error prevention. |
| **Prior Gradient Pathway (C01, C03)** | Allowed disease loss gradients to backpropagate through $\log \pi_c(x)$. | Disease loss gradients would corrupt species head representations and distort shared backbone. | Mandated **Gradient Detachment**: $\tilde{z}_c^{\text{train}} = z_c + \gamma \log(P(s_c \mid x).\operatorname{detach}())$. | Completely decouples disease loss from species head parameters. |
| **Group-Aware Splitting (C02)** | Described abstract stratified split with seed 42. | Lacked concrete group construction, pHash thresholds, connected component logic, and multi-label conflict rules. | Fully specified **7-Step Algorithmic Process**: SHA-256 + pHash (Hamming $\le 4$) connected components, atomic group bin packing, multi-label quarantine. | Guarantees deterministic, reproducible, leakage-free split generation. |
| **Distillation Feature Normalization (C03)** | Raw $L_2$ Euclidean distance $\| h_{\text{student}} - h_{\text{teacher}} \|_2^2$. | Sensitive to feature vector magnitude drift; penalizes scale changes rather than semantic orientation. | Formulated over **$L_2$-normalized feature vectors**: $\| \hat{h}_s - \hat{h}_t \|_2^2 = 2 - 2 \cos(h_s, h_t)$. | Enforces pure semantic orientation alignment in 256-dim embedding space. |
| **Operational Dataloader Semantics (C04)** | Approximate epoch exposure calculations without dataloader semantics. | Did not specify batch termination, `drop_last` behavior, or sampling with/without replacement. | Specified `drop_last = True`, exactly **$1,455$ batches/epoch**, PV without replacement, PD with replacement ($8,730$ draws). | Establishes exact, invariant tensor batch shapes ($B=32$) and dataloader mechanics. |
| **OOD Dataset Tri-Partition (C05)** | Monolithic 500-image OOD benchmark. | Conflated threshold calibration data with untouched evaluation benchmark. | Partitioned into: (1) 200-image Calibration Set, (2) 500-image Evaluation Benchmark, (3) 500-image In-Distribution Positive Leaf Retention Set. | Prevents calibration leakage into final OOD safety evaluation. |
| **Baseline Macro-F1 Provenance (C06)** | Cited $0.9976$ as general test macro-F1 baseline. | $0.9976$ is selective macro-F1 on accepted test images. True un-gated test macro-F1 is $0.9939$. | Reconciled all three values against disk artifacts: Val $= 0.9961$, Un-gated Test $= 0.993935$, Selective Test $= 0.9976$. | Eliminates metric confusion; grounds non-inferiority gate in verified ground truth. |
| **Metric Denominators & Absent Classes (C07)** | Generalized macro-F1 equations. | PlantDoc contains only 15 explicit disease classes; absent classes distorted unweighted macro-F1. | Defined **15-Class Represented Disease Macro-F1** alongside 38-class full taxonomy metric. Formalized rejection accounting. | Ensures mathematically sound evaluation without hidden $0/0$ divisions. |
| **Botanical Pre-Filter Status (C08)** | Labeled outcome `VERIFIED_PLANT`. Claimed dominant-cluster selection. | Heuristic color filtering cannot verify botanical identity. Dominant-cluster selection is unvalidated. | Renamed outcome `PROVISIONAL_PLANT_CANDIDATE`. Documented chlorosis/necrosis failure modes. Retracted dominant cluster claims. | Aligns terminology with actual computer vision capability. |
| **Architecture Verification Status (C09)** | Blended verified source code with proposed architectural additions. | Reviewers could not distinguish implemented reality from speculative design. | Categorized components into: (1) VERIFIED from source (`agrivision_cnn.py`), (2) PROPOSED ASSUMPTIONS. Defined unit test prerequisites. | Provides transparent engineering boundaries for future developers. |
| **Promotion Gate Completeness (C10)** | Checklist with informal threshold descriptions. | Lacked exact denominators, explicit artifacts, failure conditions, and blocker statuses. | Constructed comprehensive **8-column specification table** for Gates A–F. Gate E formally marked BLOCKED. | Provides unambiguous, auditable criteria for future promotion decisions. |

---

## 3. Itemized Section-by-Section Modifications

### Section 2: Baseline Evidence & Artifact Verification (C06)
- **Change:** Audited and verified all baseline metrics against physical disk artifacts (`ml/experiments/evaluation/metrics/agrivision_cnn/internal_test_metrics.json`, `best_model.pth`, and `ml/reports/phase5_research_report.md`).
- **Correction:** Established that the baseline un-gated Test Macro-F1 on PlantVillage ($N = 8,123$) is **$0.993935$** ($99.39\%$). Clarified that $0.996081$ is the Validation Split at Epoch 26, and $0.9976$ is the selective macro-F1 on accepted images under uncertainty gating in `FG-ROI-EXPERIMENT-001`.
- **Impact:** Eliminates confusion and anchors Gate D non-inferiority evaluation to physical ground truth.

### Section 3.1 & 3.3: Architectural Verification & Distillation (C03, C09)
- **Change:** Separated verified architectural components from proposed design assumptions.
- **Correction:** Verified `AgriVisionCNN` backbone structure from `ml/src/models/agrivision_cnn.py`, confirming `forward_features(x)` outputs $h \in \mathbb{R}^{256}$. Formally declared the multi-task species head, conditioned disease head, and distillation loss as proposed assumptions.
- **Distillation Update:** Formulated distillation loss over $L_2$-normalized feature representations (cosine distance) to eliminate sensitivity to vector magnitude scaling. Added mandatory unit test verification prerequisite.

### Section 3.2: Botanical Pre-Filter Terminology & Limitations (C08)
- **Change:** Replaced `VERIFIED_PLANT` with `PROVISIONAL_PLANT_CANDIDATE`.
- **Correction:** Documented that low green vegetation area ($< 15\%$) does not prove an image is non-plant (severe chlorosis, necrosis, defoliation). Detailed failure modes on green non-plants and complex multi-leaf scenes. Retracted "dominant cluster selection" as an unvalidated speculative proposal.

### Section 3.4: Dual-Candidate Conflict Resolution & Prior Detachment (C01, C03)
- **Change:** Replaced the heuristic $\max P(s \mid x) < 0.60$ assumption with an empirical Dual-Candidate Conflict Evaluation mechanism.
- **Correction:** Defined unconditioned candidate $\hat{y}_{\text{uncond}}$, conditioned candidate $\hat{y}_{\text{cond}}$, and species candidate $\hat{s}$. Formulated the conflict margin $\Delta_{\text{conflict}}$. Added rule: severe conflicts trigger quarantine and emission of `SPECIES_PATHOLOGY_CONFLICT`.
- **Gradient Detachment:** Explicitly mandated that $P(s_c \mid x)$ is detached from the computational graph during training (`P(s_c | x).detach()`), preventing disease loss from corrupting the species head.

### Section 4: Multi-Task Loss Formulation & Class Weighting (C03)
- **Change:** Reformulated loss equations with per-task normalization, effective number of samples class weighting, and empty-batch safeguards.
- **Correction:** Defined species weights $w_s$ and disease weights $v_c$ using Cui et al. effective sample frequency ($\beta = 0.999$). Ensured that if $\sum m = 0$ for any task in a batch, that task's loss is identically $0.0$.

### Section 5: Operational Sampling & Dataloader Semantics (C04)
- **Change:** Fully articulated operational dataloader epoch semantics.
- **Correction:** Specified batch size $B=32$ ($26$ PV, $6$ PD), `drop_last = True` ($1,455$ batches/epoch), PV sampled without replacement, PD sampled with replacement ($8,730$ total draws/epoch). Confirmed expected PD exposure is $3.77\times$ per epoch, and oversampling multiplier is $3.25\times$. Clarified that these are operational mechanics, not guaranteed performance.

### Section 6: Deterministic Group-Aware Partitioning Algorithm (C02)
- **Change:** Formulated a concrete 7-step algorithmic specification for group-aware splitting.
- **Correction:** Defined duplicate group construction via SHA-256 and pHash (Hamming distance $\le 4$) connected components. Specified seed-42 greedy bin packing, multi-label group quarantine, and special allocation of Spider Mites ($N=2 \rightarrow 100\%$ Train). Documented field validation blind spot for Spider Mites.

### Section 7: Independent Out-of-Distribution Validation (C05)
- **Change:** Separated OOD datasets into calibration, evaluation, and positive retention sets.
- **Correction:** Defined 200-image calibration set (never reported) and 500-image evaluation benchmark (evaluated once). Defined 500-image in-distribution positive leaf retention set for $\text{FPR}_{95}$ threshold calibration. Specified free energy score orientation, AUROC bootstrap confidence intervals, and three-tier rejection taxonomy. Formally classified Gate E as **BLOCKED**.

### Section 8: Metric Formulations & Class Eligibility (C07)
- **Change:** Explicitly defined all metric denominators and rejection accounting.
- **Correction:** Separated **15-Class Represented Disease Macro-F1** from 38-class full taxonomy macro-F1. Defined 13-species macro-F1 on PlantDoc (excluding unrepresented Orange). Mandated that in population metrics, rejected samples are counted as False Negatives in the denominator. Formulated cross-species error rate, joint accuracy, conditional accuracy, coverage, and selective accuracy.

### Section 9: Comprehensive Promotion Gates Table (C10)
- **Change:** Restructured Gates A through F into an 8-column auditable specification table.
- **Correction:** Added explicit columns for Target Dataset, Exact Denominator, Metric Definition, Threshold, Evidence Artifact Path, Failure Condition, Availability Status, and Independent Review Requirement. Formally classified Gate E as **BLOCKED** and Gate B with 13 species.
