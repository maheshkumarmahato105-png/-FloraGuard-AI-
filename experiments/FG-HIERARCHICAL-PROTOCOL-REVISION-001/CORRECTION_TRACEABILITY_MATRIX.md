# CORRECTION TRACEABILITY MATRIX: R01 THROUGH R10

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-001`  
**Target Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-001/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_1.md`  
**Audit Baseline:** `experiments/FG-HIERARCHICAL-PROTOCOL-AUDIT-001/FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md`  
**Matrix Version:** 1.0.0  
**Date:** 2026-11-25  

---

## 1. Traceability Overview

This matrix establishes direct, bidirectional traceability between the ten mandatory correction requirements (R01–R10) identified in independent audit `FG-HIERARCHICAL-PROTOCOL-AUDIT-001` and the specific sections, mathematical formulas, and governance rules in `FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_1.md`.

---

## 2. Complete Traceability Mapping (R01–R10)

| Requirement ID | Audit Reference | Defect Description | Severity | Protocol v1.1 Section | Resolution in Protocol v1.1.0 | Residual Risk & Future Action | Resolution Status |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| **R01** | **J-01** & Sec 3.1 | **PlantDoc Inventory Double-Count & Degenerate Class:** $1,306 + 756 + 256 + 2 = 2,320 \neq 2,318$. Double-counted Spider Mites ($N=2$). Also, supervising disease head with $N=2$ is degenerate. | **MEDIUM** | Section 2.3, 4.2, 4.3 | Reconciled into 15 explicit disease folders ($1,304$), Spider Mites ($2$), 10 species-only folders ($756$), and 2 ambiguous folders ($256$), totaling exactly $2,318$. Masked Spider Mites from disease head ($m_{\text{disease}} = 0.0$); retained species mask ($m_{\text{species}} = 1.0$). Total disease-supervised PlantDoc images $= 1,304$. | None. Arithmetic reconciled; label poisoning and overfitting on $N=2$ prevented. | **FULLY RESOLVED** |
| **R02** | **J-03** & Sec 6.1 | **Oversampling Multiplier Overstated:** Claimed "$\sim 4\times$ boost" over natural proportion. Actual: $18.75\% / 5.7716\% = 3.25\times$ ($-18.75\%$ relative error). | **MEDIUM** | Section 5.2 | Recalculated exact natural proportions (PV: $94.23\%$, PD: $5.77\%$), square-root temperature sampling ($P(\text{PD}) = 19.84\%$), batch allocation ($26/6$), oversampling factor ($3.25\times$), and mean epoch exposures ($3.77\times$). | None. Theoretical calculations verified and aligned with discrete batch size $B=32$. | **FULLY RESOLVED** |
| **R03** | **J-06** & Sec 8.1 | **Mathematically Impossible 80/20 Folder Split:** Mandated exact integer 80/20 split across every one of the 28 training folders, impossible for odd/small classes (Spider Mites $N=2 \rightarrow 1.6 / 0.4$). | **MEDIUM** | Section 6.1 | Revised to global stratified group-aware split ($\sim 1,854$ train / $\sim 464$ val). Allocated both Spider Mites samples to train ($N_{\text{train}} = 2, N_{\text{val}} = 0$). Documented Spider Mites validation blind spot. | Residual Risk: Spider Mites cannot be validated on PlantDoc validation data. Mitigated by PlantVillage test validation ($N=252$). | **FULLY RESOLVED** |
| **R04** | **J-05** & Sec 4.1 | **Orange Absence Distorts Species Macro-F1:** Orange has 0 images in PlantDoc train and test. Evaluating 14-species macro-F1 creates $0/0$ recall, corrupting Gate B. | **HIGH** | Section 8.1, 10.2 (Gate B) | Retained 14-species taxonomy for architecture. Formally defined PlantDoc Species Macro-F1 across the **13 represented species only**, excluding unrepresented Orange. | None. Prevents mathematical artifacts and uncalibrated metrics during model evaluation. | **FULLY RESOLVED** |
| **R05** | **J-02** & Sec 9.1 | **500-Image OOD Benchmark Missing Locally:** Gate E required 500-image OOD evaluation, but only 16 non-plant images exist locally. | **CRITICAL** | Section 9.1, 10.2 (Gate E), 12 | Specified 4 negative categories (150 structural, 100 organic, 150 non-supported flora, 100 degenerate). Formally declared dataset does NOT exist locally. Formally marked Gate E as **BLOCKED** pending acquisition. | Action Item: Ingest and verify 500-image OOD benchmark under a future authorized directive before Gate E evaluation. | **BLOCKED (BY GOVERNANCE)** |
| **R06** | **J-04**, **J-07** & Sec 7.1 | **Species-Prior Imprecision & Cascading Errors:** Stated fixed $-4.6$ penalty. Ignored cascading errors where incorrect species prediction zeroed out true disease candidate. Stage 1 heuristic overconfidence. | **HIGH** | Section 3.1, 3.4 | Revised penalty range to $[-4.605, -16.118]$ depending on distribution and $\epsilon$. Added Cascading Error Safeguard: suppresses disease head if $\max_s P(s \mid x) < 0.60$. Reclassified Stage 1 as provisional heuristic pre-filter. | Residual Risk: Heuristic filter may pass non-plant green objects. Mitigated by Stage 5 energy gate and future binary classifier. | **FULLY RESOLVED** |
| **R07** | Sec 5.3 | **Diluted Masked Loss Denominators:** Dividing masked loss sums by full batch size $B=32$ dilutes gradients when samples have $m = 0$. | **MEDIUM** | Section 5.3 | Reformulated all multi-task loss equations to divide strictly by the number of valid unmasked samples ($\sum_{i=1}^B m^{(i)}$), with explicit division-by-zero safeguards. | None. Gradients properly scaled regardless of mask density in the batch. | **FULLY RESOLVED** |
| **R08** | Sec 11.1 | **Population vs Selective Metric Ambiguity:** Lack of explicit formulas permitted reporting accuracy only on accepted images, artificially inflating perceived accuracy. | **HIGH** | Section 8.2 | Defined explicit mathematical formulations for Population Exact Accuracy (rejections count as incorrect in denominator), Selective Accuracy, Coverage, and Conditional Disease Accuracy. | None. Non-negotiable reporting rule enforces population accuracy alongside selective metrics. | **FULLY RESOLVED** |
| **R09** | Sec 2.1 | **PlantVillage Baseline Discrepancy:** $0.996081$ in checkpoint metadata vs $0.9976$ in evaluation report created confusion over non-inferiority baseline. | **LOW** | Section 2.1 | Reconciled that $0.996081$ represents Validation Split ($N = 8,127$) at Epoch 26, while $0.9976$ represents Held-Out Test Split ($N = 8,123$). Both are verified intact and consistent. | None. Discrepancy eliminated through split reconciliation. | **FULLY RESOLVED** |
| **R10** | **J-02**, **J-05** & Sec 10 | **Promotion Gate Inaccuracies & Blind Spots:** Gate B failed on 14 species; Gate E was unexecutable; Gate A lacked loss mask verification. | **CRITICAL** | Section 10 | Corrected Gate A to verify $1,014$ masked samples. Corrected Gate B to evaluate 13 represented species. Corrected Gate C to measure population accuracy ($N=236$). Formally classified Gate E as **BLOCKED**. | Action Item: Gate E unblocked only after 500-image OOD benchmark is assembled. | **FULLY RESOLVED (SPECIFICATION)** |

---

## 3. Governance Resolution Summary

- **Total Mandatory Corrections Addressed:** 10 / 10 ($100\%$)
- **Fully Resolved Specifications:** 9 / 10 (R01, R02, R03, R04, R06, R07, R08, R09, R10)
- **Governance-Blocked Items:** 1 / 10 (R05 / Gate E — explicitly acknowledged and blocked until authorized data ingestion is conducted)
- **Production Safety:** $100\%$ preserved; zero code, dataset, or checkpoint modifications.
