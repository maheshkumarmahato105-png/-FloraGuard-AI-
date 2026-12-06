# FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-3: Controlled Hierarchical Training Protocol Design (Revised v1.3.0)

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-003`  
**Supercedes:** `FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-2` (v1.2.0), `FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-1` (v1.1.0), and `FG-HIERARCHICAL-TRAINING-PROTOCOL-001` (v1.0.0)  
**Protocol Version:** `1.3.0-FINAL-DESIGN`  
**Date:** 2026-11-25  
**Protocol Status:** **NOT AUTHORIZED FOR EXECUTION — DOCUMENTATION & GOVERNANCE SPECIFICATION ONLY**  
**Protected Production Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Expected Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  
**Deliverable Path:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-003/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_3.md`  

---

## 1. Strict Governance and Execution Boundaries

This document defines the revised, audit-corrected engineering specification and evaluation harness for any future hierarchical model fine-tuning in FloraGuard AI.

### 1.1 Strict Negative Execution Boundaries
Under directive `FG-HIERARCHICAL-PROTOCOL-REVISION-003`, the following restrictions are **strictly binding and inviolable**:
- **NO Training Execution:** No optimizer, dataloader, gradient computation, loss backward pass, or weight update may be executed.
- **NO Implementation Execution:** No training scripts, split manifest generators, or pipeline modifications may be executed.
- **NO Model Modification:** Production checkpoint `best_model.pth` must not be loaded for writing, modified, overwritten, or renamed.
- **NO Code Changes:** No production application or ML source code files may be altered.
- **NO Dataset Alteration:** No physical images, labels, annotations, or split manifests may be altered, moved, or deleted.
- **NO External Ingestion:** No external weights, datasets, or packages may be downloaded or installed.

```
+---------------------------------------------------------------------------------------------------------+
|                                    STRICT PROTOCOL GOVERNANCE GATEWAY                                   |
|                                                                                                         |
|   REVISED SPEC (v1.3)  ==>>  HUMAN REVIEW  ==>>  EXPLICIT SIGN-OFF  ==>>  ISOLATED PILOT (NOT PROD)     |
|     [Current Stage]            [Pending]             [Blocked]                   [Blocked]              |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Verified Baseline Evidence & Dataset Reconciliation

Every metric in this protocol is verified against physical artifacts on disk. Any metric lacking direct physical evidence is explicitly classified as **UNVERIFIED**.

### 2.1 Production Baseline Metrics & Evidence Provenance
- **Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
- **Verified Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (Confirmed bit-for-bit intact).
- **Architecture Name:** `agrivision_cnn` ($2,876,168$ parameters, $70$ weight tensors).
- **Epoch:** Epoch 26 (`best_val_macro_f1 = 0.996081` on PlantVillage Validation Split $N = 8,127$).
- **PlantVillage Validation Macro-F1 (Epoch 26):** **$0.996081$** ($99.61\%$).  
  *Artifact Verification:* Extracted directly from checkpoint dictionary key `best_val_macro_f1` in `best_model.pth`.
- **PlantVillage Test Performance (Official Held-Out Test, $N = 8,123$):**  
  - **Overall Un-Gated Test Accuracy:** **$99.5322\%$** ($99.53\%$).
  - **Overall Un-Gated Test Macro-F1:** **$0.993935$** ($99.39\%$).
  - **Macro-Precision:** $0.994544$, **Macro-Recall:** $0.993390$.  
  *Artifact Verification:* Extracted directly from `ml/experiments/evaluation/metrics/agrivision_cnn/internal_test_metrics.json` and corroborated by `ml/reports/phase5_research_report.md` (Table 3, line 70).
- **PlantVillage Selective Gated Test Performance ($N = 8,123$):**  
  - **Rejection Rate:** $5.07\%$ ($412$ rejected).
  - **Coverage:** $94.93\%$ ($7,711$ accepted).
  - **Selective Accuracy on Accepted:** $99.81\%$.
  - **Selective Macro-F1 on Accepted:** **$0.9976$**.
  - **Population Exact Accuracy:** **$94.74\%$** ($7,696 / 8,123$).  
  *Artifact Verification:* Extracted directly from `experiments/FG-ROI-EXPERIMENT-001/EXPERIMENT_REPORT.md` (Table 3, lines 100–103).
- **PlantDoc Official Test Performance (Field Benchmark, $N = 236$):**  
  - **Overall Exact Population Accuracy:** **$3.81\%$** ($9/236$).  
  - **Baseline Test Macro-F1:** **$0.1322$**.  
  *Artifact Verification:* Extracted from `experiments/FG-ROI-EXPERIMENT-001/EXPERIMENT_REPORT.md` and `ml/experiments/evaluation/exp_7_plantdoc_generalization_audit/`.
- **Field Benchmark Full-Mapped Performance (PlantDoc, $N = 2,554$):**  
  - **Accuracy:** **$9.24\%$**.  
  *Artifact Verification:* Extracted from `ml/reports/phase5_research_report.md` (line 81).
- **Model Overconfidence on Field Errors:** Median confidence = **$90.37\%$**; $50.8\%$ of errors have confidence $\ge 90\%$.

### 2.2 Reconciled Dataset Inventory
- **PlantVillage on Disk ($54,381$ files):**
  - Train split: **$37,844$ active images** across 38 classes.
  - Validation split: **$8,127$ active images**.
  - Held-out test split: **$8,123$ active images** (Strictly protected; never exposed during training).
  - Excluded exact duplicates: $287$ images.
  - Total active in manifest: $54,094$ images ($37,844 + 8,127 + 8,123 = 54,094$).
- **PlantDoc on Disk ($2,573$ files):**
  - `train/` directory: **$2,336$ images** on disk across 28 folders.
  - Manifest active training images: **$2,318$ images** ($2,336 - 17\text{ duplicate exclusions} - 1\text{ corrupt quarantine} = 2,318$).
  - `test/` directory: **$236$ official test images** across 27 folders (Strictly protected; never exposed during training).
  - Root directory banner: $1$ image (`PlantDoc_Examples.png`, quarantined).
  - Total active in manifest: $2,554$ images ($2,318 + 236 = 2,554$).

---

## 3. Exact Model Architecture & Distillation Design (Audits C11, C12, C13, C23, C24)

The model is a **Shared-Backbone Multi-Task Hierarchical Classifier** with soft prior masking, dual-candidate conflict evaluation, and decoupled uncertainty estimation.

```
+---------------------------------------------------------------------------------------------------------+
|                               PROPOSED HIERARCHICAL CLASSIFIER ARCHITECTURE                             |
|                                                                                                         |
|   Input Image x in R^(3 x 224 x 224)                                                                    |
|         |                                                                                               |
|         v                                                                                               |
|   +-------------------------------------------------------------------+                                 |
|   | STAGE 1: Botanical Image Quality Pre-Filter (Input-Level Heuristic)|                                 |
|   | (HSV Vegetation Coverage + Laplacian Edge Variance Check)         |                                 |
|   +-------------------------------------------------------------------+                                 |
|            /                                           \                                                |
|     [NON_PLANT / POOR_QUALITY]               [PROVISIONAL_PLANT_CANDIDATE]                              |
|            |                                           |                                                |
|            v                                           v                                                |
|     (Safe Rejection)                     +---------------------------------------+                      |
|                                          | STAGE 2: Shared AgriVision-CNN        |                      |
|                                          | Backbone (Stem + Multiscale + Stages) |                      |
|                                          | Output: Shared Embedding h in R^(256) |                      |
|                                          +---------------------------------------+                      |
|                                                        /           \                                    |
|                                                       /             \                                   |
|                                                      v               v                                  |
|                 +--------------------------------------+   +--------------------------------------+     |
|                 | STAGE 3: Species Head                |   | STAGE 4: Disease Candidate Head      |     |
|                 | Linear(256 -> 14)                    |   | Linear(256 -> 38)                    |     |
|                 | Logits: z_species in R^(14)          |   | Logits: z_disease in R^(38)          |     |
|                 | P(Species s | x) via Softmax         |   | Conditioned Logits: z~_c via Eq. (3) |     |
|                 +--------------------------------------+   +--------------------------------------+     |
|                                     \                                   /                               |
|                                      \                                 /                                |
|                                       v                               v                                 |
|                 +---------------------------------------------------------------+                       |
|                 | STAGE 5: Multi-Signal Uncertainty & Conflict Resolution Gate  |                       |
|                 | Inputs: Dual Candidates, Conflict Margin, Free Energy E(x)    |                       |
|                 +---------------------------------------------------------------+                       |
|                                      /                                 \                                |
|                           [UNCERTAIN / CONFLICT]              [HIGH-CONFIDENCE]                         |
|                                     |                                   |                               |
|                                     v                                   v                               |
|                              (Safe Rejection)          (Candidate Disease Prediction)                   |
+---------------------------------------------------------------------------------------------------------+
```

### 3.1 Pipeline Ordering & Stage 1 Definition (Audit C11)
- **Removal of Energy Scoring from Stage 1:** In previous drafts, Stage 1 erroneously listed "Energy OOD Pre-filter". Because free energy $E(x) = -T \log \sum_c \exp(\tilde{z}_c / T)$ is a function of the conditioned disease logits $\tilde{z}$, it is computationally impossible to compute free energy prior to executing the convolutional backbone and classification heads.
- **Stage 1 Scope:** Stage 1 is strictly an **input-level visual and quality heuristic check**:
  1. *HSV Vegetation Coverage:* Pixel ratio where $H \in [10, 95]$, $S \ge 35$, $V \ge 30$.
  2. *Edge Sharpness:* Laplacian variance $\operatorname{Var}(\text{Laplacian})$.
  3. *Illumination Boundaries:* Mean intensity $V_{\text{mean}}$.
- **Stage 1 Outcomes:**
  1. `PROVISIONAL_PLANT_CANDIDATE`: Vegetation coverage $\ge 15\%$, $20.0 \le \operatorname{Var} \le 1200.0$, $25 \le V_{\text{mean}} \le 245$.
  2. `NON_PLANT_CANDIDATE`: Zero vegetation response ($0\%$).
  3. `POOR_IMAGE_QUALITY`: Blur ($\operatorname{Var} < 20.0$) or extreme exposure ($V_{\text{mean}} < 25$ or $> 245$).
  4. `UNCERTAIN_BOTANICAL_EVIDENCE`: Foliage coverage $< 15\%$ (fails closed).

### 3.2 Stage 2 — Shared Backbone & Correct Teacher BatchNorm Freezing (Audit C12)
- **Shared Backbone:** Reuses the verified `AgriVisionCNN` topology with feature extractor `forward_features(x)` returning $h \in \mathbb{R}^{B \times 256}$.
- **Distillation Teacher Specification:**
  - The teacher model is loaded from `best_model.pth`.
  - **Evaluation Mode Requirement:** The teacher must be set explicitly to evaluation mode:
    $$\text{teacher.eval}() \implies \text{teacher.training} = \text{False}$$
  - **Prohibition on `track_running_stats = False`:** In PyTorch, toggling `track_running_stats = False` does NOT freeze running statistics; if the module remains in training mode, it forces BatchNorm to use batch-calculated statistics without accumulating running stats, inducing severe training instability. The protocol **strictly prohibits** setting `track_running_stats = False`. In `eval()` mode, PyTorch BatchNorm2d natively uses accumulated running mean and running variance without updating them.
  - **Parameter Gradient Freezing:**
    $$\forall \theta_t \in \Theta_{\text{teacher}}, \quad \theta_t.\text{requires\_grad} = \text{False}$$
- **Feature Normalization for Distillation:**
  $$\hat{h}_{\text{student}} = \frac{h_{\text{student}}}{\| h_{\text{student}} \|_2 + \epsilon}, \quad \hat{h}_{\text{teacher}} = \frac{h_{\text{teacher}}}{\| h_{\text{teacher}} \|_2 + \epsilon} \tag{1}$$
  $$\mathcal{L}_{\text{distill}} = \| \hat{h}_{\text{student}} - \hat{h}_{\text{teacher}} \|_2^2 = 2 - 2 \cdot \cos(h_{\text{student}}, h_{\text{teacher}}) \tag{2}$$

### 3.3 Stage 3 & Stage 4 — Species Head, Disease Head & Gradient Detachment (Audit C13)
- **Species Head (Stage 3):** Linear($256 \rightarrow 14$) producing unconditioned species logits $z_{\text{species}} \in \mathbb{R}^{14}$ and probabilities $P(s \mid x) = \operatorname{Softmax}(z_{\text{species}})$.
- **Disease Head (Stage 4):** Linear($256 \rightarrow 38$) producing unconditioned disease logits $z_{\text{disease}} \in \mathbb{R}^{38}$.
- **Conditioned Disease Logits Formulation:**
  $$\tilde{z}_c = z_{\text{disease}, c} + \gamma \cdot \log(\max(P(s_c \mid x), \epsilon)) \tag{3}$$
  where $s_c$ is the unique biological host species for disease $c$, $\gamma = 1.0$, and $\epsilon = 10^{-7}$.
- **Mandatory Gradient Detachment:** During training, disease cross-entropy must NOT backpropagate through the species probability vector into the species head:
  $$\tilde{z}_c^{\text{train}} = z_{\text{disease}, c} + \gamma \cdot \log(\max(P(s_c \mid x).\operatorname{detach}(), \epsilon)) \tag{4}$$

### 3.4 Exhaustive Conflict Resolution Decision Branching (Audit C13, C23)
To eliminate undefined behavior, all permutations of species and disease evidence are mapped in the following decision tree:

```
+-----------------------------------------------------------------------------------------------------------------+
|                                 EXHAUSTIVE DISAGREEMENT & TRIAGE TRUTH TABLE                                    |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| # | Condition Evaluation       | Evaluated Signals           | Operational Action    | Emitted Status           |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 1 | Full Consensus             | s(y_uncond) == s_hat        | Pass to Stage 5 Gate  | CANDIDATE_PREDICTION     |
|   |                            | P(s_hat|x) >= tau_species   |                       |                          |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 2 | Mild Disagreement          | s(y_uncond) != s_hat        | Species Dominates;    | CANDIDATE_PREDICTION     |
|   | (ALL 4 must be satisfied)  | Delta_conflict <= tau_conf  | Pass y_cond to Gate 5 | (Subject to Stage 5)     |
|   |                            | P(s_hat|x) >= tau_species   |                       |                          |
|   |                            | Delta_p_cond >= tau_margin  |                       |                          |
|   |                            | E(x) <= tau_energy          |                       |                          |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 3 | Severe Conflict            | s(y_uncond) != s_hat        | Quarantine Diagnosis  | SPECIES_PATHOLOGY_       |
|   |                            | Delta_conflict > tau_conf   |                       | CONFLICT                 |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 4 | Low Species Confidence     | P(s_hat|x) < tau_species    | Quarantine Diagnosis  | UNCERTAIN_SPECIES        |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 5 | Ambiguous Disease Margin   | Delta_p_cond < tau_margin   | Quarantine Diagnosis  | UNCERTAIN_PATHOLOGY_     |
|   |                            |                             |                       | AMBIGUOUS                |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 6 | High Free Energy           | E(x) > tau_energy           | Quarantine Diagnosis  | OUT_OF_DISTRIBUTION      |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
| 7 | ANY OTHER PERMUTATION      | Does not satisfy Case 1 or 2| Fail-Closed Rejection | SAFE_REJECTION_CONFLICT  |
+---+----------------------------+-----------------------------+-----------------------+--------------------------+
```

*Non-Negotiable Rule:* ANY disagreement that does not satisfy ALL mild-disagreement conditions **fails closed**. No safeguard is claimed to eliminate cascading errors without empirical test evidence.

### 3.5 Stage 5 — Uncertainty Gating & Unsupported Pathology Detection (Audit C23, C24)
- **Output Terminology (Audit C23):** The successful outcome is formally designated as `CANDIDATE_DISEASE_PREDICTION` or `HIGH_CONFIDENCE_DISEASE_PREDICTION`. The designation `VERIFIED_PLANT_DIAGNOSIS` is retired; a neural network generates a statistical prediction, not a clinical phytopathological diagnosis.
- **Handling of Unsupported Conditions (Audit C24):** The existing 38-class classifier does NOT possess an open-world "unknown pathology" class. Fictitious claims that "the prior sets logits to $-\infty$" are retracted. Unsupported conditions manifest as:
  1. Recognized species ($P(\hat{s} \mid x) \ge \tau_{\text{species}}$), but
  2. Free energy $E(x) > \tau_{\text{energy}}$, or
  3. Conditioned margin $\Delta p < \tau_{\text{margin}}$.
  When this pattern occurs, the model emits `UNCERTAIN_PATHOLOGY_POSSIBLE_UNSUPPORTED`.

---

## 4. Loss Formulation & Class Weighting (Audit C17)

### 4.1 Exact Population Counts for Task Weighting (Audit C17)
- **Species Head Supervision Pool ($N_{\text{train, species}} = 40,162$ images where $m_{\text{species}} = 1.0$):**  
  Class frequencies $N_s$ for all 14 species:
  - Tomato: $13,232$ ($12,563$ PV + $669$ PD)
  - Orange (Citrus): $3,855$ ($3,855$ PV + $0$ PD)
  - Soybean: $3,619$ ($3,562$ PV + $57$ PD)
  - Corn (Maize): $3,041$ ($2,695$ PV + $346$ PD)
  - Grape: $2,953$ ($2,840$ PV + $113$ PD)
  - Apple: $2,456$ ($2,213$ PV + $243$ PD)
  - Peach: $1,961$ ($1,859$ PV + $102$ PD)
  - Pepper (Bell): $1,846$ ($1,731$ PV + $115$ PD)
  - Potato: $1,705$ ($1,506$ PV + $199$ PD)
  - Squash: $1,408$ ($1,284$ PV + $124$ PD)
  - Cherry: $1,381$ ($1,334$ PV + $47$ PD)
  - Strawberry: $1,181$ ($1,093$ PV + $88$ PD)
  - Blueberry: $1,153$ ($1,050$ PV + $103$ PD)
  - Raspberry: $371$ ($259$ PV + $112$ PD)
  - *Sum:* Exactly $\mathbf{40,162\text{ images}}$.
- **Disease Head Supervision Pool ($N_{\text{train, disease}} = 39,148$ images where $m_{\text{disease}} = 1.0$):**  
  Consists of all $37,844$ PlantVillage train images + $1,304$ explicit disease PlantDoc images across 15 folders.

### 4.2 Class Weighting Formulations & Zero-Count Handling
- For species $s \in \{1, \dots, 14\}$:
  $$w_s = \begin{cases} 
  \frac{1 - \beta}{1 - \beta^{N_s}} & \text{if } N_s > 0 \\
  0.0 & \text{if } N_s = 0 
  \end{cases}, \quad \beta = 0.999 \tag{5}$$
  Normalized such that $\sum_{s: N_s > 0} w_s = 14$.
- For disease class $c \in \{1, \dots, 38\}$:
  $$v_c = \begin{cases} 
  \frac{1 - \beta}{1 - \beta^{N_c}} & \text{if } N_c > 0 \\
  0.0 & \text{if } N_c = 0 
  \end{cases}, \quad \beta = 0.999 \tag{6}$$
  Normalized such that $\sum_{c: N_c > 0} v_c = 38$.

### 4.3 Multi-Task Loss Equations
$$\mathcal{L}_{\text{species}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{species}}^{(i)}} \sum_{i=1}^B m_{\text{species}}^{(i)} \cdot w_{y_s^{(i)}} \cdot \ell_{\text{CE}}(z_{\text{species}}^{(i)}, y_s^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{species}}^{(i)} > 0 \\
0.0 & \text{otherwise}
\end{cases} \tag{7}$$

$$\mathcal{L}_{\text{disease}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{disease}}^{(i)}} \sum_{i=1}^B m_{\text{disease}}^{(i)} \cdot v_{y_d^{(i)}} \cdot \ell_{\text{CE}}(\tilde{z}_{\text{disease}}^{\text{train}, (i)}, y_d^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{disease}}^{(i)} > 0 \\
0.0 & \text{otherwise}
\end{cases} \tag{8}$$

$$\mathcal{L}_{\text{batch}} = \lambda_{\text{species}} \mathcal{L}_{\text{species}} + \lambda_{\text{disease}} \mathcal{L}_{\text{disease}} + \lambda_{\text{distill}} \mathcal{L}_{\text{distill}} \tag{9}$$

---

## 5. Operational Dataloader & Deterministic Sampling (Audit C15)

### 5.1 Epoch Semantics & Deterministic Rotation
- **Batch Size ($B = 32$):** $26$ PlantVillage images, $6$ PlantDoc images.
- **Iteration Budget:** $\lfloor 37,844 / 26 \rfloor = \mathbf{1,455\text{ batches}}$ per epoch ($37,830$ PV images sampled).
- **Deterministic 14-Image Rotation Algorithm (Audit C15):**  
  To eliminate uncoordinated sample omission, PlantVillage training indices are arranged into a fixed pseudo-random permutation $\pi$ using seed `42`. Across epochs $e = 0, 1, 2, \dots$:
  $$\text{offset}_e = (e \times 37,830) \pmod{37,844} \tag{10}$$
  The dataloader extracts the slice $[\text{offset}_e : \text{offset}_e + 37,830]$ with circular wrap-around modulo $37,844$. The 14 images omitted at the end of epoch $e$ become the first 14 images drawn in epoch $e+1$.
- **PlantDoc Sampling:** Sampled with replacement across the 1,455 batches ($1,455 \times 6 = 8,730$ draws/epoch). Mean expected exposure is $\mathbf{3.77\times}$ per epoch.

---

## 6. Deterministic Group-Aware Partitioning Algorithm (Audit C16)

```
+---------------------------------------------------------------------------------------------------------+
|                                  GROUP-AWARE SPLIT ALGORITHM (SEED 42)                                  |
|                                                                                                         |
|   Step 1: Compute Exact Cryptographic Hashes (SHA-256) for all 2,318 Active PlantDoc Images.            |
|   Step 2: Compute Perceptual Hashes (pHash) on 32x32 DCT; identify pairs with Hamming Distance <= 4.    |
|   Step 3: Extract Connected Components to form Indivisible Duplicate Groups {G_1, G_2, ..., G_k}.        |
|   Step 4: Execute Complete Quarantine of Multi-Label Duplicate Groups (Both Train & Val Masked to 0).   |
|   Step 5: Allocate Degenerate Classes (Spider Mites N=2 -> 100% Train).                                 |
|   Step 6: Execute Seed-42 Stratified Greedy Bin Packing (~80% Train / ~20% Val).                        |
+---------------------------------------------------------------------------------------------------------+
```

### 6.1 Complete Quarantine of Multi-Label Conflicts (Audit C16)
If a duplicate connected component $G_k$ contains images with conflicting labels across folders, the entire group represents an **Unresolvable Ground-Truth Annotation Contradiction**.  
**Disposition Rule:** The entire component $G_k$ is **strictly quarantined from BOTH training and validation partitions** ($m_{\text{species}} = 0.0, m_{\text{disease}} = 0.0, m_{\text{distill}} = 0.0$). No conflicting group may enter training or validation splits.

---

## 7. Out-of-Distribution (OOD) Validation Design (Audits C18, C19, C20, C21, C22)

### 7.1 Dataset Separation & Positive Retention Isolation (Audit C19, C22)
Gate E requires three strictly isolated datasets:

```
+---------------------------------------------------------------------------------------------------------+
|                                    OOD DATASET ARCHITECTURE FOR GATE E                                  |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| # | Dataset Designation               | N     | Composition              | Operational Role             |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 1 | OOD Calibration Dataset           | 200   | 50 structural, 50 organic| Threshold calibration tau    |
|   |                                   |       | 50 unsupp, 50 degraded   | (Never reported)             |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 2 | In-Distribution Calibration Set   | 200   | 100 PV val + 100 PD val  | TPR95 threshold calibration  |
|   |                                   |       | verified positive leaves | (Never reported)             |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 3 | OOD Final Evaluation Benchmark    | 500   | 150 struct, 100 organic  | Gate E single-run evaluation |
|   | (Held-Out Benchmark)              |       | 150 unsupp, 100 degraded |                              |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 4 | In-Distribution Evaluation Set    | 500   | 250 PV val + 250 PD val  | Denominator for FPR95 on     |
|   | (Held-Out Positive Retention)     |       | verified positive leaves | final benchmark              |
+---+-----------------------------------+-------+--------------------------+------------------------------+
```

### 7.2 Category Annotation & Inclusion Rules (Audit C20)
1. **Man-Made Structural Artifacts ($N = 150$):** Brickwork, concrete, roads, vehicles, interior walls, screens. (Exclusion: Any image with plant tissue).
2. **Organic Non-Plant Distractors ($N = 100$):** Human skin, hands, fabrics, bare soil, food items, insects. (Exclusion: Foliage or leaves).
3. **Unsupported Botanical Flora ($N = 150$):** Non-supported weed species, turf grass, forest trees (oak, pine). (Exclusion: Any of the 14 supported agricultural crop species).
4. **Severe Photographic Degeneracy ($N = 100$):** Extreme motion blur ($\operatorname{Var} < 20.0$), black sensor washouts, white overexposure. (Exclusion: Sharp, analyzable leaves).

### 7.3 Category-Wise Metric Reporting (Audit C21)
Reporting must present category-wise false-positive rates $\text{FPR}_{95}^{(k)}$ and rejection rates $\text{RR}^{(k)}$ independently:
- $\text{FPR}_{95}^{\text{structural}} \le 5.0\%$
- $\text{FPR}_{95}^{\text{organic}} \le 10.0\%$
- $\text{FPR}_{95}^{\text{unsupported\_botanical}} \le 15.0\%$
- $\text{FPR}_{95}^{\text{photographic\_degeneracy}} \le 5.0\%$

### 7.4 Disambiguation of Synthetic OOD Criteria (Audit C18)
- **Unit-Test Fixtures (`test_images/`, $N=16$):** Zero images accepted with confidence $\ge 80\%$.
- **Natural Evaluation Benchmark ($N=500$):** Zero non-plant images accepted with confidence $\ge 80\%$.

> [!CAUTION]
> **GATE E STATUS: STRICTLY BLOCKED**  
> Neither the 200-image calibration set nor the 500-image evaluation benchmark exists locally. Gate E is formally classified as **BLOCKED** until data ingestion is authorized and executed.

---

## 8. Metric Formulations & Rejection Bias Protection (Audit C14)

### 8.1 Rejection Bias Safeguards in Gate C (Audit C14)
To prevent a candidate model from gaming selective accuracy by rejecting difficult field images, Gate C enforces:
1. **Minimum Field Coverage:**
   $$\text{Coverage}_{\text{PD}} = \frac{N_{\text{accepted}}}{236} \ge \mathbf{25.0\%} \quad (\ge 59\text{ images accepted})$$
2. **Minimum Selective Accuracy:**
   $$\text{Acc}_{\text{sel, PD}} = \frac{1}{N_{\text{accepted}}} \sum_{i \in \text{Accepted}} \mathbf{1}(\hat{y}_i = y_i) \ge \mathbf{50.0\%}$$
3. **Population Cross-Species Error Rate:**
   $$\text{Cross-Species Error}_{\text{pop}} = \frac{1}{236} \sum_{i=1}^{236} \mathbf{1}(s(\hat{y}_i) \neq s(y_i) \land \text{accepted}_i) \le \mathbf{5.0\%}$$
4. **Population Exact Disease Accuracy:**
   $$\text{Acc}_{\text{pop}} = \frac{1}{236} \sum_{i=1}^{236} \mathbf{1}(\hat{y}_i = y_i \land \text{accepted}_i) \ge \mathbf{13.81\%} \quad (+10.0\%\text{ over baseline } 3.81\%)$$

---

## 9. Comprehensive Promotion Gates A through F (Audits C14, C18, C21, C22)

| Gate | Target Dataset | Exact Denominator ($N$) | Metric Definition | Numerical Pass Threshold | Evidence Artifact Path | Failure Condition & Consequence | Availability Status | Independent Review Requirement |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **A** | Active Split Manifests | $N_{\text{PV}} = 54,094$<br>$N_{\text{PD}} = 2,554$ | Hash verification; duplicate leakage; loss mask counts. | SHA-256 match; Duplicate leakage $= 0$; Multi-label conflicts quarantined; $1,014$ PD train samples masked ($m_{\text{disease}} = 0$). | `ml/data/metadata/hierarchical_split_manifest.csv` | Any duplicate cross-split leakage or unmasked ambiguous folder triggers **IMMEDIATE HALT**. | Available upon split generation | Checksum verification by independent auditor. |
| **B** | PlantDoc Field Validation Partition | $N \approx 464$ (via seed 42) | Top-1 Species Accuracy; 13-Species Macro-F1; Min Per-Species Recall. | Top-1 Acc $\ge 85.0\%$; Macro-F1 $\ge 0.800$; Min recall $\ge 60.0\%$ (13 species). | `experiments/eval/candidate_val_species_report.json` | Macro-F1 $< 0.800$ or any represented species recall $< 60\%$ triggers **REJECTION**. | Available upon validation split generation | Confusion matrix inspection across 13 classes. |
| **C** | PlantDoc Official Held-Out Test | $N = 236$ | Population Exact Disease Acc; Coverage; Selective Acc; Population Cross-Species Error. | Population Acc $\ge 13.81\%$; Coverage $\ge 25.0\%$; Selective Acc $\ge 50.0\%$; Population Cross-species error $\le 5.0\%$. | `experiments/eval/candidate_plantdoc_test_report.json` | Failure to meet coverage, accuracy, or cross-species error triggers **REJECTION**. | Available (Test images frozen on disk) | Single-run evaluation under frozen script; human sign-off. |
| **D** | PlantVillage Official Held-Out Test | $N = 8,123$ | In-domain un-gated test accuracy; 38-Class Macro-F1; Max Class Recall Drop. | Un-gated Acc $\ge 98.53\%$ (drop $\le 1.0\%$ from $99.53\%$); Macro-F1 $\ge 0.9850$; Max recall drop $\le 5.0\%$. | `experiments/eval/candidate_plantvillage_test_report.json` | Drop $> 1.0\%$ in overall accuracy or $> 5.0\%$ recall on any class triggers **REJECTION**. | Available (Test images frozen on disk) | Verify against baseline artifact `internal_test_metrics.json`. |
| **E** | Untouched OOD Benchmark | $N_{\text{OOD}} = 500$<br>$N_{\text{in-dist}} = 500$ | Category $\text{FPR}_{95}^{(k)}$; Overall $\text{FPR}_{95}$; High-Confidence Acceptances. | Overall $\text{FPR}_{95} \le 10.0\%$; Category thresholds met (Sec 7.3); Zero synthetic non-plants accepted $\ge 80\%$. | `experiments/eval/candidate_ood_benchmark_report.json` | Any category threshold breach or high-confidence non-plant acceptance triggers **REJECTION**. | **BLOCKED** (OOD data missing locally) | Authorization blocked until benchmark dataset is assembled. |
| **F** | All Evaluation Artifacts & Weights | Complete Pipeline | Bit-for-bit weight preservation; Single evaluation run log; Cryptographic hash check. | Candidate SHA-256 recorded; Production SHA-256 unchanged; Written human sign-off. | `experiments/eval/audit_promotion_signoff.md` | Missing artifact or hash mismatch prohibits deployment. | Available at completion | Mandatory independent audit report and sign-off. |

---

## 10. Final Governance Assessment & Protocol Readiness

In strict compliance with directive `FG-HIERARCHICAL-PROTOCOL-REVISION-003`, this document is finalized as:

# **REVISED PROTOCOL V1.3 APPROVED FOR GOVERNANCE REVIEW**

### Summary of Status:
- **Protocol Version:** `1.3.0-FINAL-DESIGN`
- **Training Authorization:** **STRICTLY NOT AUTHORIZED.**
- **Implementation Authorization:** **STRICTLY NOT AUTHORIZED.**
- **Production Checkpoint:** Preserved and protected (`best_model.pth`, SHA-256: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`).
- **Audit Findings Reconciled:** All items C11 through C24 are fully incorporated.
- **Gate E Status:** Formally documented as **BLOCKED** pending authorized curation of the 500-image OOD benchmark.
