# FG-HIERARCHICAL-TRAINING-PROTOCOL-001: Controlled Hierarchical Training Protocol Design

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-TRAINING-PROTOCOL-001`  
**Protocol Version:** 1.0.0-PROPOSAL  
**Date:** 2026-11-24  
**Protocol Status:** **NOT AUTHORIZED FOR EXECUTION — DESIGN AND GOVERNANCE ONLY**  
**Protected Production Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Expected SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  
**Deliverable Path:** `experiments/FG-HIERARCHICAL-TRAINING-PROTOCOL-001/FG_HIERARCHICAL_TRAINING_PROTOCOL.md`  

---

## 1. Strict Governance and Execution Boundaries

This document defines the formal engineering protocol and validation harness for any future model training intended to address the laboratory-to-field generalization collapse in FloraGuard AI.

### 1.1 Strict Negative Execution Boundaries
Under directive `FG-HIERARCHICAL-TRAINING-PROTOCOL-001`, the following actions are **strictly prohibited**:
- **NO Training Execution:** No optimizer, dataloader, gradient computation, backpropagation pass, or weight update may be executed.
- **NO Model Modification:** The production checkpoint `best_model.pth` must not be loaded for writing, modified, overwritten, or renamed.
- **NO Code Changes:** No production application or ML source code files may be altered.
- **NO Dataset Alteration:** No physical images, labels, annotations, or split manifests may be altered, moved, or deleted.
- **NO Threshold Modification:** Production preprocessing, uncertainty gating, and response thresholds must remain untouched.
- **NO External Ingestion:** No external weights, datasets, or packages may be downloaded or installed.

```
+---------------------------------------------------------------------------------------------------------+
|                                    STRICT PROTOCOL GOVERNANCE GATEWAY                                   |
|                                                                                                         |
|   DESIGN ONLY  ==>>  HUMAN REVIEW  ==>>  EXPLICIT SIGN-OFF  ==>>  ISOLATED PILOT RUN (NOT PRODUCTION)   |
|   [Current Stage]      [Pending]             [Blocked]                       [Blocked]                  |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Verified Baseline Evidence

Every architectural and procedural decision in this protocol is grounded in verified empirical findings from audits `FG-LOCAL-DIAG-001`, `FG-MODEL-AUDIT-001`, `Exp-7`, `Exp-8`, `Exp-9`, `Exp-10`, `FG-ROI-EXPERIMENT-001`, `FG-FIELD-ROOT-CAUSE-002`, and `FG-TRAINING-READINESS-003`.

### 2.1 Production Baseline Metrics
- **Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
- **Verified SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (Confirmed bit-for-bit intact).
- **Architecture:** `agrivision_cnn` ($2,876,168$ parameters, $70$ weight tensors).
- **In-Domain Test Performance (PlantVillage, $N = 8,123$):** Overall exact accuracy = **$99.53\%$**, macro-F1 = **$0.9976$**.
- **Field Test Performance (PlantDoc Official Test, $N = 236$):** Overall exact accuracy = **$3.81\%$** (Baseline) / **$3.39\%$** (Foliage ROI).
- **Field Benchmark Performance (PlantDoc Full Mapped, $N = 2,554$):** Accuracy = **$9.24\%$**.
- **Model Overconfidence on Field Errors:** Median confidence = **$90.37\%$**; $50.8\%$ of errors have confidence $\ge 90\%$.

### 2.2 Reconciled Dataset Availability
- **PlantVillage on Disk ($54,381$ images):**
  - Training split: **$37,844$ active images** across 38 classes.
  - Validation split: **$8,127$ active images**.
  - Held-out test split: **$8,123$ active images** (Strictly protected; never touched during training).
  - Excluded exact duplicates: $287$ images.
- **PlantDoc on Disk ($2,573$ images):**
  - `train/` subdirectory: **$2,336$ images** on disk ($2,318$ active in manifest across 28 folders; $17$ duplicate exclusions, $1$ corrupt quarantine).
  - `test/` subdirectory: **$236$ official test images** across 27 folders (Strictly protected; never touched during training).
  - Root directory banner: $1$ image (`PlantDoc_Examples.png`, quarantined).
- **Label Evidence Breakdown in PlantDoc `train/` ($N = 2,318$):**
  - `VERIFIED_DISEASED`: **16 folders, $1,306$ active images ($56.34\%$)** with biologically explicit pathology.
  - `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN`: **10 folders, $756$ active images ($32.61\%$)** where host species is known but health status is unverified ($>48\%$ show visible necrosis/chlorosis).
  - `AMBIGUOUS_LABEL`: **2 folders, $256$ active images ($11.04\%$)** (`Corn leaf blight` and `Apple rust leaf`).
  - `VERIFIED_HEALTHY`: **0 folders, 0 images ($0.0\%$)**. Zero certified healthy foliage exists in PlantDoc.
  - `ABSENT_FROM_PLANTDOC`: **10 production classes** have zero ground-truth representations in PlantDoc.

---

## 3. Exact Model Architecture Design

The proposed model is a **Shared-Backbone Multi-Task Hierarchical Classifier** with soft prior masking and decoupled uncertainty estimation.

```
+---------------------------------------------------------------------------------------------------------+
|                               PROPOSED HIERARCHICAL CLASSIFIER ARCHITECTURE                             |
|                                                                                                         |
|   Input Image x in R^(3 x 224 x 224)                                                                    |
|         |                                                                                               |
|         v                                                                                               |
|   +-------------------------------------------------------------------+                                 |
|   | STAGE 1: Botanical Verification Gate                              |                                 |
|   | (HSV Vegetation Coverage + Edge Density + Energy OOD Pre-filter)  |                                 |
|   +-------------------------------------------------------------------+                                 |
|            /                                           \                                                |
|     [NON_PLANT / POOR_QUALITY]                  [VERIFIED_PLANT]                                        |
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
|                 | P(Species s | x) via Softmax         |   | Masked Logits: z~_disease in R^(38)  |     |
|                 +--------------------------------------+   +--------------------------------------+     |
|                                     \                                   /                               |
|                                      \                                 /                                |
|                                       v                               v                                 |
|                 +---------------------------------------------------------------+                       |
|                 | STAGE 5: Multi-Signal Uncertainty & Rejection Gate            |                       |
|                 | Inputs: Free Energy E(x), Top-2 Margin, Species Prior Weight  |                       |
|                 +---------------------------------------------------------------+                       |
|                                      /                                 \                                |
|                           [UNCERTAIN / UNSUPPORTED]           [HIGH-CONFIDENCE]                         |
|                                     |                                   |                               |
|                                     v                                   v                               |
|                              (Safe Rejection)                (Verified Plant Diagnosis)                 |
+---------------------------------------------------------------------------------------------------------+
```

### 3.1 Stage 1 — Botanical Image Verification
- **Purpose:** Fast, fail-closed pre-filter ensuring the input photograph contains analyzable plant foliage before convolutional inference.
- **Separated Status Outcomes:**
  1. `VERIFIED_PLANT`: Foliage area $\ge 15\%$, edge sharpness within operational range, valid leaf structures detected.
  2. `NON_PLANT`: Architecture, vehicles, furniture, animals, screenshots, or pure noise ($0\%$ vegetation response).
  3. `POOR_IMAGE_QUALITY`: Extreme motion blur (Laplacian variance $< 20.0$), extreme underexposure ($V_{\text{mean}} < 25$), or severe sensor washout ($V_{\text{mean}} > 245$).
  4. `UNCERTAIN`: Mixed scenes where background clutter dominates foliage ($< 15\%$ foliage coverage).
  5. `VERIFICATION_UNAVAILABLE`: Corrupted payload, invalid MIME type, or decode failure.
- **Limitations of Classical Green-Color Filtering:**  
  The current OpenCV HSV mask ($H \in [10, 95]$, $S \ge 35$, $V \ge 30$) fails on severe chlorosis (bright bleached yellow leaves), late-stage necrosis (charcoal black or dry brown foliage), and green non-leaf objects (green fabric, plastic toys, turf).
- **Future Architectural Requirement:** In a subsequent phase, Stage 1 will be replaced by a dedicated, lightweight binary botanical classifier (e.g., MobileNetV4-Small trained on ImageNet non-plants vs. plant foliage). For this protocol, Stage 1 uses multi-spectral thresholding with conservative rejection.

### 3.2 Stage 2 — Shared Feature Backbone (AgriVision-CNN)
- **Reused Components:**
  - **Conv Stem:** Conv2d($3 \rightarrow 32$, $3\times 3$, stride 2) + BatchNorm + ReLU.
  - **Multi-Scale Inception Block:** Parallel $3\times 3$ ($32\text{ch}$) and $5\times 5$ ($32\text{ch}$) convolutions with $1\times 1$ projection $\rightarrow 64\text{ch}$.
  - **Residual Stages:**
    - Stage 1: 2 Residual Blocks with SE attention ($64\text{ch}$, stride 2).
    - Stage 2: 2 Residual Blocks with SE attention ($128\text{ch}$, stride 2).
    - Stage 3: 2 Residual Blocks with SE attention ($256\text{ch}$, stride 2).
  - **Global Average Pooling:** AdaptiveAvgPool2d(($1, 1$)) producing a shared representation vector $h \in \mathbb{R}^{256}$.
- **Initialization & Layer Staging:**
  - The shared backbone weights are initialized directly from `best_model.pth`.
  - **Phase A (Initial 5 Epochs):** Conv Stem, Multi-Scale block, and Stage 1 are **strictly frozen** (`requires_grad = False`). Only Stage 2, Stage 3, and the new classification heads are trained.
  - **Phase B (Subsequent Fine-Tuning):** Stage 1, 2, and 3 are unfrozen with differential learning rates ($\text{lr}_{\text{backbone}} \le 10^{-5}$, $\text{lr}_{\text{head}} = 10^{-3}$). Conv stem remains frozen to protect basic edge filters.

### 3.3 Stage 3 — 14-Class Species Identification Head
- **Architecture:** Linear($256 \rightarrow 14$) operating on the shared embedding $h$:
  $$z_{\text{species}} = W_{\text{species}} h + b_{\text{species}}, \quad W_{\text{species}} \in \mathbb{R}^{14 \times 256}, \; b_{\text{species}} \in \mathbb{R}^{14}$$
- **Species Target Classes ($S = 14$):**
  1. Apple, 2. Blueberry, 3. Cherry, 4. Corn (Maize), 5. Grape, 6. Orange (Citrus), 7. Peach, 8. Pepper (Bell), 9. Potato, 10. Raspberry, 11. Soybean, 12. Squash, 13. Strawberry, 14. Tomato.
- **Species Loss:** Multi-class cross-entropy with inverse effective number sample weighting:
  $$\mathcal{L}_{\text{species}} = - \sum_{s=1}^{14} y_{\text{species}, s} \log \frac{\exp(z_{\text{species}, s})}{\sum_{j=1}^{14} \exp(z_{\text{species}, j})}$$

### 3.4 Stage 4 — Species-Conditioned Disease Head
The central failure of the 38-class flat classifier is cross-species pathogen leakage (e.g., Potato Late Blight predicted as Tomato Late Blight in $41.2\%$ of cases). Stage 4 eliminates this through **Soft Species-Prior Masking**:

```
+---------------------------------------------------------------------------------------------------+
|                        SPECIES-CONDITIONED DISEASE MASKING FORMULATION                            |
|                                                                                                   |
|   Let z_disease in R^(38) be the unconditioned disease logits from Linear(256 -> 38).             |
|   Let P(s | x) in [0, 1] be the predicted species probability vector from Stage 3.                |
|   Let M in {0, 1}^(14 x 38) be the binary species-disease compatibility incidence matrix.         |
|                                                                                                   |
|   The species-conditioned prior for disease class c is:                                           |
|       pi_c(x) = sum_(s=1)^14 P(s | x) * M_(s, c)                                                  |
|                                                                                                   |
|   The conditioned disease logit z~_c is:                                                          |
|       z~_c = z_disease,c + gamma * log( max( pi_c(x), eps ) )                                     |
|                                                                                                   |
|   where gamma = 1.0 (prior strength) and eps = 1e-7 (numerical stability).                        |
+---------------------------------------------------------------------------------------------------+
```

#### Comparison of Architectural Approaches:
1. **Hard Species Masking (Rejected):** Setting $z_c = -\infty$ for any disease not in the argmax species $\hat{s} = \operatorname{argmax}_s P(s \mid x)$.  
   *Failure Mode:* If Stage 2 makes a borderline species error (e.g., Peach misclassified as Apple with $51\%$ vs $49\%$), all correct Peach diseases are zeroed out, guaranteeing an unrecoverable catastrophic cascading error.
2. **Soft Species-Prior Masking (RECOMMENDED):** Adding the logarithmic species prior $\log \pi_c(x)$ smoothly scales candidate logits. When species confidence is high ($P(\text{Potato}) = 0.99$), non-potato diseases receive a $-4.6$ logit penalty, suppressing false cross-species alarms. When species confidence is split, multiple candidate species remain evaluable without artificial zeroing.
3. **Dedicated Per-Species Sub-Heads (Rejected):** 14 separate linear heads.  
   *Failure Mode:* Classes with 1 disease (Blueberry, Raspberry, Squash, Orange) have degenerate single-output heads. Parameters increase unnecessarily.

### 3.5 Stage 5 — Independent Multi-Signal Uncertainty and Rejection Gate
To prevent the model's observed $90.37\%$ median overconfidence on out-of-domain images, Stage 5 implements a **quad-signal rejection gate**:
1. **Free Energy Score ($E(x)$):**
   $$E(x) = - T \cdot \log \sum_{c=1}^{38} \exp\left( \frac{\tilde{z}_c}{T} \right), \quad T = 1.5$$
   If $E(x) > \tau_{\text{energy}}$, the input is out-of-distribution (unfamiliar background, non-plant, or foreign object).
2. **Top-2 Conditioned Margin ($\Delta p$):**
   $$\Delta p = p_{(1)} - p_{(2)}$$
   If $\Delta p < \tau_{\text{margin}}$, the disease diagnosis is ambiguous between competing conditions.
3. **Species Confidence ($P(s^* \mid x)$):**
   If $\max_s P(s \mid x) < \tau_{\text{species}}$, the host plant species cannot be reliably resolved.
4. **Energy-Margin Rejection Rule:**
   $$\text{Decision} = \begin{cases} 
   \text{REJECT (UNCERTAIN)} & \text{if } E(x) > \tau_{\text{energy}} \text{ or } \Delta p < \tau_{\text{margin}} \text{ or } \max_s P(s \mid x) < \tau_{\text{species}} \\
   \text{ACCEPT (DIAGNOSIS)} & \text{otherwise}
   \end{cases}$$
   *Governing Rule:* Rejection thresholds $\tau_{\text{energy}}$, $\tau_{\text{margin}}$, and $\tau_{\text{species}}$ **must be calibrated exclusively on the validation split**; test set data must never be consulted during calibration.

---

## 4. Exact Dataset Supervision and Loss Masking

A core audit finding of `FG-TRAINING-READINESS-003` was that $48\%$ of PlantDoc "healthy" folders contain visible necrosis, chlorosis, and spots. Supervised training without sample-level loss masking causes severe label poisoning.

### 4.1 Sample-Level Loss Eligibility Rules
Every training image $i$ is assigned three independent binary loss masks:
- $m_{\text{species}}^{(i)} \in \{0, 1\}$: Authorizes gradient backpropagation into the Stage 3 Species Head.
- $m_{\text{disease}}^{(i)} \in \{0, 1\}$: Authorizes gradient backpropagation into the Stage 4 Disease Head.
- $m_{\text{distill}}^{(i)} \in \{0, 1\}$: Authorizes knowledge distillation from the frozen production checkpoint.

### 4.2 Complete Sample Eligibility Matrix

| Dataset Group | Subsets Included | Active Sample Count | Species Loss Mask ($m_{\text{species}}$) | Disease Loss Mask ($m_{\text{disease}}$) | Distillation Mask ($m_{\text{distill}}$) | Governing Rationale & Label Safety Constraint |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **PlantVillage Train** | All 38 classes | $37,844$ | **1.0** | **1.0** | **1.0** | Fully verified laboratory ground truth; supervises species, disease, and teacher distillation. |
| **PlantDoc Explicit Disease** | 16 verified disease folders | $1,306$ | **1.0** | **1.0** | **0.0** | Biologically unambiguous pathology; supervises species and disease. Teacher distillation disabled (teacher is uncalibrated on field images). |
| **PlantDoc Species-Only** | 10 folders (`Apple leaf`, `Peach leaf`, etc.) | $756$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Host species is verified; **disease status is unverified**. Zero disease loss prevents label poisoning from natural foliar blemishes. |
| **PlantDoc Ambiguous Blight** | `Corn leaf blight` | $178$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Blight complex conflates Northern, Southern, and Anthracnose blights. Safe for Corn species; masked from Northern Blight disease head. |
| **PlantDoc Taxonomic Rust** | `Apple rust leaf` | $78$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Covers multiple *Gymnosporangium* rust species. Safe for Apple species; masked from Cedar Apple Rust disease head. |
| **PlantDoc Spider Mites** | `Tomato two spotted spider mites` | $2$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Sample size ($N=2$) is statistically degenerate; cannot supervise a 256-dim subspace without extreme overfitting. |
| **Quarantined Corrupt** | `cropped-symptom_potato_late_blight.jpg` | $1$ | **0.0** | **0.0** | **0.0** | Corrupt/truncated file; completely excluded from dataloader. |
| **Quarantined Duplicates** | 17 byte-level duplicates in PlantDoc | $17$ | **0.0** | **0.0** | **0.0** | Excluded to prevent data leakage and memorization. |
| **PlantVillage Test** | Official held-out test split | $8,123$ | **0.0** | **0.0** | **0.0** | **STRICTLY PROTECTED:** Zero exposure during training or model selection. |
| **PlantDoc Official Test** | Official held-out test split | $236$ | **0.0** | **0.0** | **0.0** | **STRICTLY PROTECTED:** Zero exposure during training or model selection. |

### 4.3 Total Effective Supervised Training Sample Counts
- **Total Samples Supervising Species Head ($m_{\text{species}} = 1.0$):**  
  $$37,844\text{ (PV)} + 1,306\text{ (PD Exp)} + 756\text{ (PD Spec)} + 178\text{ (Corn Blight)} + 78\text{ (Apple Rust)} = \mathbf{40,162\text{ images}}$$
- **Total Samples Supervising Disease Head ($m_{\text{disease}} = 1.0$):**  
  $$37,844\text{ (PV)} + 1,306\text{ (PD Exp)} = \mathbf{39,150\text{ images}}$$
  *(Note: Exactly $1,014$ PlantDoc images are safely masked out of disease loss to eliminate label poisoning).*

---

## 5. PlantVillage and PlantDoc Domain Sampling Design

### 5.1 Rejection of the 50/50 Sampling Rule
The audit proved that a $50\%$ PlantVillage / $50\%$ PlantDoc batch sampling ratio forces each PlantDoc image to be drawn $\sim 16.3\times$ per epoch, inducing severe memorization of static field backgrounds and overfitting on small classes.

### 5.2 Recommended Sampling: Temperature-Scaled Domain Balancing
We define a dual-source sampling mechanism with temperature $\alpha = 0.5$ (square-root scaling):
$$P(\text{PlantDoc}) = \frac{\sqrt{N_{\text{PD}}}}{\sqrt{N_{\text{PV}}} + \sqrt{N_{\text{PD}}}} = \frac{\sqrt{2318}}{\sqrt{37844} + \sqrt{2318}} \approx \frac{48.15}{194.53 + 48.15} \approx \mathbf{19.8\%}$$
$$P(\text{PlantVillage}) = 1.0 - P(\text{PlantDoc}) \approx \mathbf{80.2\%}$$

#### Batch Composition (Batch Size $B = 32$):
- **PlantVillage Samples per Batch:** $26$ images ($\sim 81.25\%$).
- **PlantDoc Samples per Batch:** $6$ images ($\sim 18.75\%$).
- **Effective Exposure:** This gives PlantDoc field images a **$4\times$ relative sampling boost** over pure random concatenation while ensuring each PlantDoc image is sampled at most $\sim 3\text{--}4\times$ per epoch, eliminating degenerative background memorization.

### 5.3 Batch Loss Formulation with Masked Multi-Task Objectives
For each batch of $B = 32$ images:
$$\mathcal{L}_{\text{batch}} = \frac{1}{B} \sum_{i=1}^B \left[ m_{\text{species}}^{(i)} \cdot \mathcal{L}_{\text{species}}(x_i, y_s^{(i)}) + m_{\text{disease}}^{(i)} \cdot \mathcal{L}_{\text{disease}}(x_i, y_d^{(i)}) + m_{\text{distill}}^{(i)} \cdot \lambda_{\text{distill}} \mathcal{L}_{\text{distill}}(x_i) \right]$$
where:
- $\mathcal{L}_{\text{species}}$ is the 14-class cross-entropy loss.
- $\mathcal{L}_{\text{disease}}$ is the 38-class conditioned disease cross-entropy loss.
- $\mathcal{L}_{\text{distill}} = \| f_{\text{student}}(x_i) - f_{\text{teacher}}(x_i) \|_2^2$ is the $L_2$ feature distillation loss penalizing drift from the frozen production checkpoint on PlantVillage samples ($\lambda_{\text{distill}} = 0.5$).

---

## 6. Training and Validation Split Design

To ensure reproducible science and prevent data leakage, all validation data must be partitioned strictly from the training corpus.

```
+---------------------------------------------------------------------------------------------------------+
|                                    SPLIT PARTITIONING ARCHITECTURE                                      |
|                                                                                                         |
|   1. PlantVillage Corpus (54,094 Active):                                                               |
|      - Train Split:         37,844 Images (Used for training)                                           |
|      - Validation Split:     8,127 Images (Used for in-domain validation & early stopping)              |
|      - Official Test Split:  8,123 Images (STRICTLY UNTOUCHED HELD-OUT BENCHMARK)                       |
|                                                                                                         |
|   2. PlantDoc Corpus (2,554 Active):                                                                    |
|      - Official Test Split:    236 Images (STRICTLY UNTOUCHED HELD-OUT FIELD BENCHMARK)                 |
|      - Active Train Pool:    2,318 Images                                                               |
|           |                                                                                             |
|           +-- 80% Stratified Train Split:      1,854 Images (Used for training)                         |
|           +-- 20% Stratified Validation Split:   464 Images (Used for field model selection)            |
+---------------------------------------------------------------------------------------------------------+
```

### 6.1 Stratified Group-Aware Partitioning Rules for PlantDoc
The $2,318$ active PlantDoc training images must be partitioned into:
- **PlantDoc Train Partition ($80\%$):** Exactly **$1,854$ images**.
- **PlantDoc Validation Partition ($20\%$):** Exactly **$464$ images**.

#### Mandatory Partitioning Constraints:
1. **Stratified by Folder:** Every one of the 28 training folders must maintain an exact $80/20$ split ratio.
2. **Duplicate Group Quarantine:** Any images sharing identical pixel or perceptual hashes must be assigned to the same partition; no duplicate group may span the train/validation boundary.
3. **Seed Fixation:** The split must be generated deterministically using random seed `42` and serialized to `ml/data/metadata/hierarchical_split_manifest.csv` before training begins.

---

## 7. Catastrophic Forgetting Prevention Plan

Fine-tuning on out-of-domain data risks erasing the model's $99.53\%$ in-domain diagnostic competence. The protocol enforces seven interlocking technical safeguards:

| # | Safeguard Strategy | Operational Mechanism | Pass Condition / Failure Threshold |
| :---: | :--- | :--- | :--- |
| 1 | **Continuous In-Domain Replay** | $80.2\%$ of every training batch consists of PlantVillage images. | In-domain representations receive continuous gradient reinforcement. |
| 2 | **Staged Layer Freezing** | Epochs 1–5: Freeze Conv Stem, Multi-Scale block, and Stage 1. | Protects fundamental Gabor-like edge and texture filters from gradient shock. |
| 3 | **Differential Learning Rates** | $\text{lr}_{\text{backbone}} = 10^{-5}$, $\text{lr}_{\text{heads}} = 10^{-3}$ with Cosine Annealing. | Prevents large weight updates in convolutional feature extractors. |
| 4 | **Feature Distillation Loss** | $\mathcal{L}_{\text{distill}} = \| h_{\text{new}}(x) - h_{\text{orig}}(x) \|_2^2$ applied to PlantVillage samples. | Penalizes semantic drift in the 256-dim embedding space ($\lambda = 0.5$). |
| 5 | **Dual-Domain Early Stopping** | Evaluate $\text{Val-Macro-F1}_{\text{PV}}$ and $\text{Val-Macro-F1}_{\text{PD}}$ every epoch. | **Abort training** if $\text{Val-Macro-F1}_{\text{PV}}$ drops by $> 1.0\%$ below $0.996$. |
| 6 | **Per-Class Recall Guardrails** | Log recall for all 38 classes individually on PlantVillage validation. | **Alert and evaluate** if any individual class drops by $> 5.0\%$. |
| 7 | **Strict Checkpoint Preservation** | Candidate weights saved to isolated experiment path; production checkpoint is read-only. | Zero risk of overwriting `best_model.pth`. |

---

## 8. Species and Disease Evaluation Design

Evaluation must measure host crop identification separately from disease diagnosis to prevent masking cross-species errors.

### 8.1 Evaluated Metrics Hierarchy

```
+---------------------------------------------------------------------------------------------------------+
|                                  METRIC REPORTING HIERARCHY (N = All Images)                            |
+---------------------------------------------------------------------------------------------------------+
| LEVEL 1: SPECIES RECOGNITION (14 Classes + Non-Plant)                                                   |
|   - Top-1 Species Accuracy (%): Correct species / All evaluated images                                 |
|   - Species Macro-Precision, Macro-Recall, Macro-F1                                                     |
|   - 14x14 Species Confusion Matrix                                                                      |
|   - Species Rejection Rate (%): Samples with max P(s|x) < tau_species                                   |
+---------------------------------------------------------------------------------------------------------+
| LEVEL 2: DISEASE DIAGNOSIS (Conditional on Species)                                                     |
|   - Conditional Disease Accuracy (%): Correct disease / Images where Species was Correct                |
|   - Cross-Species Diagnosis Error (%): Images diagnosed with a disease belonging to the wrong species   |
|   - End-to-End Joint Accuracy (%): Both Species and Disease exactly correct / All evaluated images      |
|   - Disease Macro-Precision, Macro-Recall, Macro-F1                                                     |
+---------------------------------------------------------------------------------------------------------+
| LEVEL 3: SELECTIVE RISK & COVERAGE                                                                      |
|   - Overall Exact Population Accuracy (%): Exactly correct / All N test images (including rejections)  |
|   - Selective Accuracy on Accepted (%): Exactly correct / Accepted images only                         |
|   - Coverage (%): Accepted images / All N test images                                                   |
|   - Non-Plant False Acceptance Rate (%): Non-plant images accepted as valid disease                     |
|   - High-Confidence Error Count: Misclassifications with confidence >= 0.80                             |
+---------------------------------------------------------------------------------------------------------+
```

#### Non-Negotiable Reporting Rule:
Every evaluation report must present metrics across **ALL evaluated images** (population accuracy where rejected samples count as 0 correct) alongside selective metrics. **Reporting accuracy only on accepted images is strictly prohibited**, as it artificially inflates performance by discarding difficult cases.

---

## 9. Out-of-Distribution (OOD) Validation Design

The audit established that the current 16-image non-plant cohort is statistically inadequate. A dedicated OOD validation protocol is required before production deployment.

### 9.1 Required OOD Benchmark Composition ($N = 500$ Images)
A separate OOD evaluation set must be assembled prior to Gate E sign-off, partitioned into four distinct failure modes:
1. **Man-Made Structural Artifacts ($N = 150$):** Brick buildings, concrete walls, asphalt roads, motor vehicles, interior desks, electronic screens.
2. **Organic Non-Plant Distractors ($N = 100$):** Human hands/skin, clothing fabrics, soil/mulch without leaves, food items, animals/insects.
3. **Unsupported Botanical Flora ($N = 150$):** Weeds, turf grass, deciduous forest trees (oak, maple), houseplants (monstera, ficus) not belonging to the 14 supported species.
4. **Severe Photographic Degeneracy ($N = 100$):** Extreme motion blur, lens flare, pitch-black frames, solid white saturation, high sensor noise.

### 9.2 OOD Evaluation Metrics
- **$\text{FPR}_{95}$ (False Positive Rate at $95\%$ True Positive Rate):** The percentage of OOD negative images incorrectly accepted as valid plant diseases when the decision threshold is set to accept $95\%$ of true in-distribution leaves.
- **AUROC (Area Under the Receiver Operating Characteristic):** Discrimination power between valid leaves and OOD distractors using the free energy score $E(x)$.
- **Target Safety Threshold:** $\text{FPR}_{95} \le 10.0\%$ (No more than $10\%$ of non-plant images accepted when $95\%$ of real crops are passed).

---

## 10. Exact Model Replacement Pass/Fail Gates

A candidate model trained under this protocol must pass **all six gates sequentially**. Failure at any single gate results in immediate rejection of the candidate checkpoint.

```
+---------------------------------------------------------------------------------------------------------+
|                                     PROMOTION PASS/FAIL GATEWAY                                         |
|                                                                                                         |
|   [GATE A: Data Integrity]        ==>> Pass: Zero leakage & loss masks verified                         |
|              |                                                                                          |
|   [GATE B: Species Recognition]   ==>> Pass: Species Macro-F1 >= 0.80 on field data                     |
|              |                                                                                          |
|   [GATE C: Disease Diagnosis]     ==>> Pass: Field accuracy improves; cross-species error <= 5%         |
|              |                                                                                          |
|   [GATE D: Non-Inferiority]       ==>> Pass: PlantVillage accuracy drop <= 1.0%                         |
|              |                                                                                          |
|   [GATE E: OOD Safety]            ==>> Pass: FPR95 <= 10.0% on non-plant benchmark                      |
|              |                                                                                          |
|   [GATE F: Independent Review]    ==>> Pass: Single test evaluation + human sign-off                    |
+---------------------------------------------------------------------------------------------------------+
```

### Detailed Gate Specifications:

#### Gate A — Data & Loss Integrity
- [ ] Split manifest hash verified with zero duplicate leakage across partitions.
- [ ] All 10 species-only PlantDoc folders verified to have `disease_loss_weight = 0.0`.
- [ ] Official test splits ($8,123$ PV, $236$ PD) verified strictly untouched.

#### Gate B — Species Recognition Competence
- [ ] Top-1 Species Accuracy on PlantDoc Validation Split $\ge 85.0\%$.
- [ ] Species Macro-F1 on PlantDoc Validation Split $\ge 0.800$.
- [ ] No single supported species exhibits recall $< 60.0\%$.

#### Gate C — Real-World Disease Diagnostic Improvement
- [ ] Overall exact accuracy on PlantDoc Official Test ($N = 236$) improves by at least **$+10.0$ percentage points** over baseline (Baseline = $3.81\% \rightarrow$ Target $\ge 13.81\%$).
- [ ] PlantDoc Official Test Macro-F1 improves over baseline ($0.1322 \rightarrow$ Target $\ge 0.2500$).
- [ ] Cross-species false diagnoses decrease from $41.2\%$ to $\le 5.0\%$ of errors.

#### Gate D — In-Domain Non-Inferiority (Catastrophic Forgetting Check)
- [ ] PlantVillage Held-Out Test Accuracy ($N = 8,123$) remains **$\ge 98.53\%$** (maximum allowable degradation $\le 1.0\%$ from $99.53\%$).
- [ ] PlantVillage Macro-F1 remains $\ge 0.9850$ (baseline $0.9976$).
- [ ] No individual production class suffers a recall drop $> 5.0\%$ compared to the baseline checkpoint.

#### Gate E — Out-of-Distribution Safety Gate
- [ ] Non-plant false acceptance rate on the 500-image OOD benchmark $\le 10.0\%$ at $95\%$ true leaf retention ($\text{FPR}_{95} \le 10\%$).
- [ ] Zero synthetic non-plant images (brick building, vehicle, desk) accepted with confidence $\ge 80\%$.

#### Gate F — Final Independent Verification & Promotion
- [ ] Evaluation executed exactly once under frozen protocol scripts.
- [ ] Full prediction log CSV and confusion matrices committed to audit archive.
- [ ] Candidate checkpoint SHA-256 recorded.
- [ ] Explicit human review and authorization granted before any file replacement.

---

## 11. Required Failure Analysis Protocol

When a production input produces ambiguous or conflicting signals, the system must follow a deterministic fail-closed decision hierarchy:

```
+---------------------------------------------------------------------------------------------------------+
|                               FAIL-CLOSED DECISION RESOLUTION TREE                                      |
+---+------------------------------------+--------------------------+-------------------------------------+
| # | Encountered Condition              | System Operational Action| Emitted User Status                 |
+---+------------------------------------+--------------------------+-------------------------------------+
| 1 | Stage 1 foliage coverage < 15%     | Halt pipeline            | NON_PLANT_DETECTED                  |
| 2 | Stage 1 Laplacian variance < 20.0  | Halt pipeline            | POOR_IMAGE_QUALITY (BLUR)           |
| 3 | Stage 3 species confidence < 0.60  | Quarantine diagnosis     | UNCERTAIN_SPECIES                   |
| 4 | Stage 4 disease conflicts species  | Suppress disease head    | UNCERTAIN_PATHOLOGY                 |
| 5 | Stage 5 free energy E(x) > tau     | Quarantine diagnosis     | OUT_OF_DISTRIBUTION                 |
| 6 | Image contains multiple species    | Select dominant cluster  | UNCERTAIN (MULTI_SPECIES)           |
| 7 | Leaf is heavily damaged/shriveled  | Energy gate triggers     | UNCERTAIN (DAMAGE_AMBIGUOUS)        |
| 8 | Disease is unsupported in taxonomy | Prior sets logits to -inf| UNSUPPORTED_CONDITION               |
+---+------------------------------------+--------------------------+-------------------------------------+
```

*Mandatory Safety Policy:* Under no circumstances may the application invent a plant disease (e.g. Tomato Early Blight fallback) when model confidence is low or input characteristics conflict with the host crop taxonomy.

---

## 12. Remaining Unresolved Questions

Before human authorization of training execution, the following technical items remain open for investigation:
1. **OOD Benchmark Acquisition:** The 500-image negative benchmark described in Section 9 must be compiled and checksum-verified locally.
2. **Optimal Prior Weight ($\gamma$):** The soft-masking parameter $\gamma \in [0.5, 2.0]$ must be swept on the PlantDoc validation partition ($N = 464$) to confirm optimal regularization.
3. **Class Imbalance in PlantDoc Disease Folders:** Extreme imbalance in PlantDoc train ($178$ Corn blight vs $2$ Spider mites) may require excluding minor classes with $N < 10$ from disease loss.

---

## 13. Final Governance Assessment

In strict accordance with the instructions of directive `FG-HIERARCHICAL-TRAINING-PROTOCOL-001`, this protocol is finalized as:

# **PROTOCOL READY FOR HUMAN REVIEW**

### Explicit Governance Safeguards:
- **Execution Status:** **NOT AUTHORIZED.** This document represents a proposed technical protocol only.
- **Model State:** Protected production checkpoint `best_model.pth` is untouched (SHA-256: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`).
- **Code State:** Zero production code, scripts, or manifests have been altered.
- **Next Step:** Awaiting explicit human review and written authorization before any implementation script or training command may be run.
