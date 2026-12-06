# REVISION CHANGELOG: Protocol v1.0.0 to v1.1.0

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-001`  
**Target Document:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-001/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_1.md`  
**Source Baseline:** `experiments/FG-HIERARCHICAL-TRAINING-PROTOCOL-001/FG_HIERARCHICAL_TRAINING_PROTOCOL.md`  
**Independent Audit Baseline:** `experiments/FG-HIERARCHICAL-PROTOCOL-AUDIT-001/FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md`  
**Changelog Version:** 1.0.0  
**Date:** 2026-11-25  

---

## 1. Executive Summary of Protocol Revision

Protocol v1.0.0-PROPOSAL established the foundational multi-task hierarchical architecture, loss-masking rules, and gating framework. However, independent audit `FG-HIERARCHICAL-PROTOCOL-AUDIT-001` revealed ten critical deficiencies spanning inventory arithmetic, sampling multipliers, split constraints, metric definitions, and OOD benchmark availability.

Protocol v1.1.0-REVISED incorporates full, mathematically verified corrections for all ten findings (R01–R10), eliminating arithmetic discrepancies, aligning loss denominators with active sample counts, providing realistic split rules for small classes, safeguarding against cascading species errors, and explicitly classifying Gate E as blocked pending benchmark acquisition.

---

## 2. Mathematical Reconciliation Summary

| Mathematical Property | Protocol v1.0.0 Claim | Independent Audit Reality | Protocol v1.1.0 Specification | Justification & Impact |
| :--- | :--- | :--- | :--- | :--- |
| **PlantDoc Active Train Sum** | $1,306 + 756 + 256 + 2 = 2,320$ | $16$ explicit folders ($N = 1,306$) already include Spider Mites ($N = 2$). Sum was $2,320 \neq 2,318$. | $1,304\text{ (15 folders)} + 2\text{ (Spider Mites)} + 756\text{ (10 species)} + 256\text{ (2 ambiguous)} = \mathbf{2,318}$. | Eliminates double-counting of Spider Mites. Perfect equality with active manifest rows. |
| **PlantDoc Disease Supervision** | $1,306$ images ($56.34\%$) | Spider Mites ($N=2$) is statistically degenerate for a 256-dim subspace. | Exactly **$1,304$ images** ($56.26\%$). Spider Mites disease loss masked ($m_{\text{disease}} = 0.0$). | Prevents catastrophic overfitting on $N=2$ field samples. |
| **Total Supervised Samples** | Species: $40,162$<br>Disease: $39,150$ | Double-counting inflated disease head by 2 samples. | Species: **$40,162$** ($37,844 + 2,318$)<br>Disease: **$39,148$** ($37,844 + 1,304$). | Exact match between active dataset rows and loss eligibility. |
| **Domain Oversampling Multiplier** | "$\sim 4\times$ boost" over random concatenation | $18.75\% / 5.7716\% = 3.2487\times$ | **$3.25\times$** ($3.2487\times$ exact). | Corrects $-18.75\%$ relative error in protocol prose. |
| **Mean PlantDoc Epoch Exposures** | $3\text{--}4\times$ | $1,455.54 \text{ steps} \times 6 / 2,318 = 3.7676\times$ | **$3.77\times$** per epoch (strictly within $3\text{--}4\times$). | Confirms temperature scaling $\alpha = 0.5$ avoids background memorization. |
| **Logit Penalty Assumption** | Fixed "$-4.6$ logit penalty" | $\log(P(s_c \mid x))$ depends on probability distribution and $\epsilon$. | Range: **$-4.605$ to $-16.118$**. Clamped at $\log(10^{-7}) = -16.118$. | Accurately describes gradient behavior during species uncertainty. |
| **Loss Function Denominators** | Divided by full batch size $B=32$ ($\frac{1}{B} \sum m \cdot \ell$) | Dilutes gradients when samples are masked ($m=0$). | Divided strictly by valid unmasked count: $\frac{1}{\sum_{i=1}^B m^{(i)}} \sum_{i=1}^B m^{(i)} \ell^{(i)}$. | Preserves gradient scale regardless of batch mask composition. |
| **PlantDoc Species Macro-F1** | 14-species average | Orange (*Citrus sinensis*) has $0$ field images in PlantDoc ($0/0$ recall). | Evaluated across the **13 represented species only**. | Prevents false distortion or deflation of species macro-F1. |
| **PlantVillage Baseline Reference** | $0.996$ vs $0.9976$ ambiguity | $0.996081$ is Validation ($N=8,127$); $0.9976$ is Test ($N=8,123$). | Explicitly distinguished as two valid, non-conflicting splits. | Eliminates ambiguity regarding baseline non-inferiority target. |

---

## 3. Section-by-Section Revision Diff Log

### Section 2: Verified Baseline Evidence & Dataset Reconciliation
- **Original Rule (v1.0.0):** Listed PlantDoc training breakdown as $16$ folders ($1,306$ images), $10$ folders ($756$ images), $2$ folders ($256$ images), and Spider Mites ($2$ images), totaling $2,320$ images.
- **Defect (Audit R01):** Double-counted Spider Mites ($N = 2$), creating a 2-sample discrepancy against the $2,318$ active training images.
- **Revised Rule (v1.1.0):** Reconciled into 15 explicit disease folders ($1,304$ images), 1 degenerate Spider Mites folder ($2$ images), 10 species-only folders ($756$ images), and 2 ambiguous folders ($256$ images), summing to exactly $2,318$ images.
- **Technical Justification:** Ensures perfect mathematical reconciliation between directory manifests and loss-masking logic.

### Section 3.1: Stage 1 Botanical Image Verification
- **Original Rule (v1.0.0):** Presented Stage 1 (HSV coverage + edge density) as an operational pre-filter for plant verification.
- **Defect (Audit R06):** Heuristic thresholds cannot reliably reject non-plant green objects (fabric, turf, plastic).
- **Revised Rule (v1.1.0):** Formally reclassified Stage 1 as a **provisional heuristic pre-filter**, not a certified detector. Added an explicit requirement for future replacement by a trained binary neural classifier.
- **Technical Justification:** Accurately reflects algorithmic limitations and prevents false confidence in color-based gating.

### Section 3.4: Stage 4 Species-Conditioned Disease Head & Cascading Safeguards
- **Original Rule (v1.0.0):** Stated that soft prior masking adds a fixed $-4.6$ logit penalty to non-target diseases.
- **Defect (Audit R06):** Mathematical imprecision; penalty ranges from $-4.605$ to $-16.118$. Furthermore, lack of a safeguard allowed incorrect species predictions to propagate cascading errors.
- **Revised Rule (v1.1.0):** Updated logit penalty range to $[-4.605, -16.118]$. Added an explicit **Cascading Error Safeguard**: if species confidence $\max_s P(s \mid x) < \tau_{\text{species}} = 0.60$, the disease head is suppressed, and `UNCERTAIN_SPECIES` is emitted.
- **Technical Justification:** Prevents confident incorrect species predictions from zeroing out the true disease candidate via heavy logit penalties.

### Section 4: Exact Dataset Supervision and Loss Masking
- **Original Rule (v1.0.0):** Authorized disease loss on all 16 explicit disease folders ($N = 1,306$), including Spider Mites ($N = 2$).
- **Defect (Audit R01):** $N = 2$ field samples is statistically degenerate to supervise a 256-dimensional feature subspace, risking extreme gradient volatility and background memorization.
- **Revised Rule (v1.1.0):** Set $m_{\text{disease}} = 0.0$ for `Tomato two spotted spider mites leaf` ($N = 2$). Kept $m_{\text{species}} = 1.0$. Total disease-supervised PlantDoc samples reduced to $1,304$.
- **Technical Justification:** Protects disease feature representations from overfitting to 2 specific photographs while still allowing species learning.

### Section 5: Sampling & Batch Loss Equations
- **Original Rule (v1.0.0):** Claimed $\sim 4\times$ oversampling boost. Divided batch loss by full batch size $B = 32$.
- **Defect (Audit R02, R07):** Actual boost is $3.25\times$. Dividing masked loss sums by $B$ dilutes gradients when samples have $m = 0$.
- **Revised Rule (v1.1.0):** Updated text to exact $3.25\times$ oversampling factor ($18.75\% / 5.7716\%$). Restructured loss equations to divide strictly by $\sum m^{(i)}$ with division-by-zero safeguards.
- **Technical Justification:** Ensures gradient magnitude reflects learning signal rather than mask sparsity.

### Section 6: Training and Validation Split Design
- **Original Rule (v1.0.0):** Mandated exact 80/20 split across every one of the 28 training folders.
- **Defect (Audit R03):** Mathematically impossible for small classes (e.g. Spider Mites $N = 2 \rightarrow 1.6 / 0.4$).
- **Revised Rule (v1.1.0):** Revised to global stratified group-aware split ($\sim 1,854$ train / $\sim 464$ val). Assigned both Spider Mites samples to train ($N_{\text{train}} = 2, N_{\text{val}} = 0$). Documented validation blind spot.
- **Technical Justification:** Resolves fractional sample impossibility and guarantees deterministic split generation.

### Section 8: Species and Disease Evaluation Design
- **Original Rule (v1.0.0):** Evaluated Species Macro-F1 across all 14 species on PlantDoc.
- **Defect (Audit R04):** Orange has 0 images in PlantDoc, creating an undefined $0/0$ recall that distorts macro-F1.
- **Revised Rule (v1.1.0):** Defined PlantDoc Species Macro-F1 strictly across the **13 represented species**. Formalized population accuracy versus selective accuracy equations.
- **Technical Justification:** Prevents mathematical artifacts from corrupting model promotion evaluation.

### Section 9: Out-of-Distribution Validation Design
- **Original Rule (v1.0.0):** Mandated evaluation on a 500-image OOD benchmark.
- **Defect (Audit R05):** The 500-image benchmark does not exist locally; only 16 non-plant images are available.
- **Revised Rule (v1.1.0):** Explicitly declared that the 500-image benchmark does NOT currently exist locally and must be curated under a future authorized directive.
- **Technical Justification:** Prevents unexecutable dependencies from stalling protocol governance.

### Section 10: Promotion Gates A through F
- **Original Rule (v1.0.0):** Gate B evaluated 14 species; Gate E treated as immediately actionable.
- **Defect (Audit R05, R10):** Gate B failed on Orange; Gate E could not be evaluated without the missing 500-image dataset.
- **Revised Rule (v1.1.0):** Gate B updated to 13 represented species. Gate E formally marked as **BLOCKED** pending dataset curation. Gate A verified for $1,014$ masked samples.
- **Technical Justification:** Establishes honest, executable criteria for model validation and promotion.
