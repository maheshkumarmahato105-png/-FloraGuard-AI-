# REVISION 002 TRACEABILITY MATRIX: C01 THROUGH C10

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-002`  
**Target Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-002/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_2.md`  
**Changelog Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-002/REVISION_002_CHANGELOG.md`  
**Matrix Version:** 2.0.0  
**Date:** 2026-11-25  

---

## 1. Traceability Overview

This matrix establishes bidirectional traceability for all ten correction mandates (C01 through C10) defined under directive `FG-HIERARCHICAL-PROTOCOL-REVISION-002`, mapping identified defects in Protocol v1.1 to concrete mathematical, algorithmic, and governance resolutions in Protocol v1.2.

---

## 2. Complete Traceability Mapping (C01–C10)

| ID | Focus Area | Pre-Existing Defect in v1.1 | Protocol v1.2 Section | Concrete Technical Resolution in Protocol v1.2.0 | Residual Risk / Engineering Dependency | Resolution Status |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| **C01** | **Species-Prior Cascading Errors** | Assumed single threshold ($\max P(s \mid x) < 0.60$) prevents cascading errors. Prior gradients unconstrained. | Section 3.4 | Replaced assumption with **Dual-Candidate Evaluation**: compares unconditioned $\hat{y}_{\text{uncond}}$ and conditioned $\hat{y}_{\text{cond}}$. Evaluates conflict margin $\Delta_{\text{conflict}}$. Quarantines severe conflicts with `SPECIES_PATHOLOGY_CONFLICT`. Mandated **Gradient Detachment** of species prior during training. Thresholds tuned on validation partition only. | Residual Risk: Empirical sensitivity of $\tau_{\text{conflict}}$ must be swept on validation data. Claim of complete prevention retracted. | **FULLY RESOLVED** |
| **C02** | **Group-Aware Split Algorithm** | Described abstract split without concrete hashing, duplicate handling, or conflict resolution. | Section 6 | Specified **7-Step Algorithmic Process**: SHA-256 + pHash (Hamming $\le 4$) connected components, atomic group greedy bin packing (Seed 42), multi-label group quarantine, and Spider Mites allocation ($N_{\text{train}}=2, N_{\text{val}}=0$). Separated PD field validation from PV lab validation. | No manifest or dataset modified under this directive; to be executed under authorized pilot. | **FULLY RESOLVED** |
| **C03** | **Loss & Gradient Correctness** | Loss used full batch denominator $B$; distillation used unnormalized Euclidean distance; prior gradients not detached. | Section 3.3, 4.2, 4.3 | Reformulated all loss functions to divide strictly by active unmasked sample counts ($\sum m^{(i)}$). Formulated distillation over $L_2$-normalized feature representations (cosine distance). Froze teacher parameters and BatchNorm running stats. Added per-task effective sample weighting (Cui et al.). Detached prior from disease loss. | Prerequisite: Unit test verifying distillation cosine similarity $= 1.0$ under identity initialization. | **FULLY RESOLVED** |
| **C04** | **Operational Sampling** | Dataloader batch termination, `drop_last` behavior, and sample replacement mechanics unspecified. | Section 5 | Specified `drop_last = True` ($1,455$ batches/epoch, $B=32$), PlantVillage sampled without replacement, PlantDoc sampled with replacement ($8,730$ draws/epoch). Confirmed $3.77\times$ mean exposure and $3.25\times$ oversampling multiplier. Distinguished operational mechanics from empirical convergence. | Operational sampling defined; actual empirical convergence subject to future pilot run. | **FULLY RESOLVED** |
| **C05** | **Independent OOD Evaluation** | Monolithic 500-image benchmark conflated threshold calibration with evaluation. Missing data unacknowledged. | Section 7, 9 (Gate E) | Partitioned OOD evaluation into: (1) 200-image Calibration Set, (2) 500-image Evaluation Benchmark, (3) 500-image In-Distribution Positive Leaf Retention Set. Defined free energy score orientation, $\text{FPR}_{95}$, AUROC with bootstrap 95% CI. Formally declared data missing and Gate E **BLOCKED**. | Blocker: 500-image OOD benchmark must be curated and verified under a future authorized directive. | **BLOCKED (BY GOVERNANCE)** |
| **C06** | **Baseline Evidence Verification** | Cited $0.9976$ as general test macro-F1 baseline without distinguishing validation vs selective test splits. | Section 2.1 | Verified baseline metrics against physical disk artifacts: Un-gated Test Macro-F1 $= \mathbf{0.993935}$ (`internal_test_metrics.json`), Validation Macro-F1 at Epoch 26 $= \mathbf{0.996081}$ (`best_model.pth`), Selective Gated Test Macro-F1 $= \mathbf{0.9976}$ (`EXPERIMENT_REPORT.md`). Corrected all baseline citations. | All metrics grounded in physical disk artifacts. Zero unverified metrics remain in baseline. | **FULLY RESOLVED** |
| **C07** | **Metric Definitions & Denominators** | Generalized macro-F1 equations did not handle absent PlantDoc classes or rejection denominators. | Section 8 | Separated **15-Class Represented Disease Macro-F1** from 38-class full taxonomy metric. Defined 13-species macro-F1 on PlantDoc (excluding unrepresented Orange). Mandated that in population metrics, rejected samples count as False Negatives in the denominator. Formulated cross-species error, joint accuracy, and conditional accuracy. | Mathematically closed formulations with explicit denominators. | **FULLY RESOLVED** |
| **C08** | **Botanical Pre-Filter Terminology** | Labeled outcome `VERIFIED_PLANT`. Claimed dominant-cluster selection. Low vegetation treated as non-plant. | Section 3.2, 11 | Renamed outcome `PROVISIONAL_PLANT_CANDIDATE`. Documented chlorosis, necrosis, and green non-plant failure modes. Low green coverage classified as uncertain botanical evidence. Retracted dominant cluster claims as speculative proposal. | Color-based filter documented as coarse pre-filter; neural binary detector required in future. | **FULLY RESOLVED** |
| **C09** | **Architecture & Distillation Evidence** | Blended verified source code features with proposed multi-task additions without distinction. | Section 3.1, 3.3 | Explicitly categorized components into: (1) VERIFIED from source (`agrivision_cnn.py`), (2) PROPOSED ASSUMPTIONS. Defined teacher/student feature compatibility ($h \in \mathbb{R}^{256}$). Established mandatory unit test verification prerequisites before training. | Proposed architecture remains un-implemented until authorized under future implementation directive. | **FULLY RESOLVED** |
| **C10** | **Promotion Gate Completeness** | Promotion gates lacked exact denominators, evidence artifacts, failure conditions, and blocker statuses. | Section 9 | Restructured Gates A through F into comprehensive **8-column specification table**. Specified exact denominators ($N = 54,094; 2,554; \sim 464; 236; 8,123; 500$), metric definitions, artifacts, and failure conditions. Formally marked Gate E as **BLOCKED** and Gate B with 13 species. | Clear, unambiguous, auditable pass/fail criteria established for future evaluation. | **FULLY RESOLVED** |

---

## 3. Governance Resolution Summary

- **Total Review Corrections Addressed:** 10 / 10 ($100\%$)
- **Fully Resolved Specifications:** 9 / 10 (C01, C02, C03, C04, C06, C07, C08, C09, C10)
- **Governance-Blocked Items:** 1 / 10 (C05 / Gate E — explicitly acknowledged, documented, and blocked until authorized data ingestion is conducted)
- **Production Safety:** $100\%$ preserved; zero code, dataset, or checkpoint modifications.
