# FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-2: Controlled Hierarchical Training Protocol Design (Revised v1.2.0)

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-002`  
**Supercedes:** `FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-1` (v1.1.0-REVISED) and `FG-HIERARCHICAL-TRAINING-PROTOCOL-001` (v1.0.0-PROPOSAL)  
**Protocol Version:** `1.2.0-FINAL-DESIGN`  
**Date:** 2026-11-25  
**Protocol Status:** **NOT AUTHORIZED FOR EXECUTION — DOCUMENTATION & GOVERNANCE SPECIFICATION ONLY**  
**Protected Production Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Expected Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  
**Deliverable Path:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-002/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_2.md`  

---

## 1. Strict Governance and Execution Boundaries

This document establishes the revised, mathematically validated engineering specification and evaluation harness for any future hierarchical model fine-tuning in FloraGuard AI.

### 1.1 Strict Negative Execution Boundaries
Under directive `FG-HIERARCHICAL-PROTOCOL-REVISION-002`, the following restrictions are **strictly binding and inviolable**:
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
|   REVISED SPEC (v1.2)  ==>>  HUMAN REVIEW  ==>>  EXPLICIT SIGN-OFF  ==>>  ISOLATED PILOT (NOT PROD)     |
|     [Current Stage]            [Pending]             [Blocked]                   [Blocked]              |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Verified Baseline Evidence & Dataset Reconciliation (Audit C06)

Every metric in this protocol is verified against physical artifacts on disk. Any metric lacking direct physical evidence is explicitly classified as **UNVERIFIED**.

### 2.1 Production Baseline Metrics & Evidence Provenance (Audit C06)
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

> [!IMPORTANT]
> **Reconciliation of PlantVillage Macro-F1 Values (Audit C06):**  
> Prior documentation referenced $0.996081$, $0.9939$, and $0.9976$ without distinguishing their operational evaluation contexts:
> 1. **$0.996081$ ($99.61\%$):** Validation Macro-F1 on the in-domain **Validation Split ($N = 8,127$)** at Epoch 26.
> 2. **$0.993935$ ($99.39\%$):** Standard un-gated Test Macro-F1 on the **Held-Out Test Split ($N = 8,123$)**.
> 3. **$0.9976$ ($99.76\%$):** Selective Macro-F1 evaluated strictly on the $94.93\%$ of test images that passed uncertainty gating in `FG-ROI-EXPERIMENT-001`.
> All three numbers are verified against disk artifacts and represent distinct, non-conflicting metrics.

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

### 2.3 Master PlantDoc Training Inventory
The 28 active training folders in PlantDoc ($N = 2,318$) are partitioned as follows:
- **Explicit Disease Folders (Excluding Spider Mites):** 15 folders, **$1,304$ active images** ($56.26\%$). Verified pathology; mapped 1-to-1 to production disease classes.
- **Degenerate Spider Mites Folder:** 1 folder (`Tomato two spotted spider mites leaf`), **$2$ active images** ($0.09\%$). Tomato host verified; disease supervision masked ($m_{\text{disease}} = 0.0$) due to extreme sample sparsity.
- **Species-Only Folders:** 10 folders (`Apple leaf`, `Peach leaf`, etc.), **$756$ active images** ($32.61\%$). Host species verified; health status unverified ($>48\%$ show visible necrosis/chlorosis). Masked from disease head ($m_{\text{disease}} = 0.0$).
- **Ambiguous Blight and Rust Folders:** 2 folders (`Corn leaf blight` $N = 178$; `Apple rust leaf` $N = 78$), **$256$ active images** ($11.04\%$). Conflate multiple biological pathogens. Masked from disease head ($m_{\text{disease}} = 0.0$).
- **Total Active Training Pool:** Exactly **$2,318$ images** ($1,304 + 2 + 756 + 256 = 2,318$).

---

## 3. Exact Model Architecture & Distillation Design (Audits C01, C08, C09)

The model is a **Shared-Backbone Multi-Task Hierarchical Classifier** with soft prior masking, dual-candidate conflict evaluation, and decoupled uncertainty estimation.

```
+---------------------------------------------------------------------------------------------------------+
|                               PROPOSED HIERARCHICAL CLASSIFIER ARCHITECTURE                             |
|                                                                                                         |
|   Input Image x in R^(3 x 224 x 224)                                                                    |
|         |                                                                                               |
|         v                                                                                               |
|   +-------------------------------------------------------------------+                                 |
|   | STAGE 1: Botanical Verification Pre-Filter (Provisional Heuristic)|                                 |
|   | (HSV Vegetation Coverage + Edge Density + Energy OOD Pre-filter)  |                                 |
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
|                 | P(Species s | x) via Softmax         |   | Conditioned Logits: z~_c via Eq. (2) |     |
|                 +--------------------------------------+   +--------------------------------------+     |
|                                     \                                   /                               |
|                                      \                                 /                                |
|                                       v                               v                                 |
|                 +---------------------------------------------------------------+                       |
|                 | STAGE 5: Multi-Signal Uncertainty & Conflict Resolution Gate  |                       |
|                 | Inputs: Dual Candidates, Conflict Margin, Energy E(x)         |                       |
|                 +---------------------------------------------------------------+                       |
|                                      /                                 \                                |
|                           [UNCERTAIN / CONFLICT]              [HIGH-CONFIDENCE]                         |
|                                     |                                   |                               |
|                                     v                                   v                               |
|                              (Safe Rejection)                (Verified Plant Diagnosis)                 |
+---------------------------------------------------------------------------------------------------------+
```

### 3.1 Verification Status of Architectural Components (Audit C09)
To prevent unverified engineering assumptions from being treated as established facts:
- **VERIFIED from Source Documentation (`ml/src/models/agrivision_cnn.py`):**
  - Stem: Conv2d($3 \rightarrow 32$, $3\times 3$, stride 2, padding 1, bias=False) + BatchNorm2d + ReLU.
  - MultiScaleFeatureBlock: Parallel $3\times 3$ ($32\text{ch}$) and $5\times 5$ ($32\text{ch}$) branches with $1\times 1$ projection to $64\text{ch}$.
  - Residual Stages: 3 stages with SE channel attention ($64\text{ch} \rightarrow 128\text{ch} \rightarrow 256\text{ch}$, strides 2, 2, 2).
  - Feature Extraction Method: `forward_features(x)` is an existing class method returning tensor $h \in \mathbb{R}^{B \times 256}$.
  - Classifier Head: `nn.Linear(256, 38)` preceded by `nn.Dropout(p=0.30)`.
- **PROPOSED ASSUMPTIONS (Not Yet Implemented in Source Code):**
  - Multi-task Linear Species Head: `nn.Linear(256, 14)` attached to shared $h$.
  - Species-conditioned soft-masking prior formula in forward pass.
  - Feature distillation loss module $\mathcal{L}_{\text{distill}}$ between student and teacher.
  - Dual-candidate conflict resolution logic.

### 3.2 Stage 1 — Botanical Verification Pre-Filter (Audit C08)
- **Terminology Update:** The outcome label is formally designated as `PROVISIONAL_PLANT_CANDIDATE`. The designation `VERIFIED_PLANT` is discarded because heuristic color filtering cannot verify botanical identity.
- **Known Failure Modes & Limitations:**
  1. *Severe Chlorosis:* Heavily yellowed or bleached foliage falls outside the classical green hue window ($H \in [10, 95]$), triggering false non-plant rejections.
  2. *Necrosis and Defoliation:* Charcoal rot, late-stage blight, or desiccated brown leaves have near-zero saturation, incorrectly triggering low-vegetation rejection. Low green foliage area ($< 15\%$) **must not be treated as conclusive proof of a non-plant image**.
  3. *Green Non-Plant Distractors:* Green textiles, painted wood, turf grass, and plastic items exhibit high green coverage and bypass the filter.
  4. *Multi-Leaf / Complex Background Scenes:* When an image contains multiple overlapping crop leaves or weed foliage, classical color filtering cannot separate individual leaves.
- **Speculative Proposals Retracted:** Prior references to "dominant cluster selection" are retracted as unvalidated speculative proposals. In the absence of bounding-box object detection (e.g. YOLOv8) or instance segmentation (Mask R-CNN), overlapping foliage produces an unsegmented mixed visual embedding.
- **Filter Outcomes:**
  1. `PROVISIONAL_PLANT_CANDIDATE`: Foliage coverage $\ge 15\%$, edge variance $20.0 \le \operatorname{Var}(\text{Laplacian}) \le 1200.0$.
  2. `NON_PLANT_CANDIDATE`: Man-made architecture, vehicles, electronics ($0\%$ vegetation response).
  3. `POOR_IMAGE_QUALITY`: Extreme blur ($\operatorname{Var} < 20.0$), underexposure ($V_{\text{mean}} < 25$), or saturation ($V_{\text{mean}} > 245$).
  4. `UNCERTAIN_BOTANICAL_EVIDENCE`: Mixed scenes, necrotic or chlorotic foliage ($< 15\%$ green coverage). Handled via fail-closed safe rejection.

### 3.3 Stage 2 — Shared Feature Backbone & Teacher/Student Distillation (Audit C03, C09)
- **Backbone Re-use:** Direct instantiation of `AgriVisionCNN` with shared representation $h \in \mathbb{R}^{256}$.
- **Teacher/Student Compatibility:** Both student and teacher architectures share the identical backbone definition. When input $x$ is passed through `forward_features(x)`, both produce vectors of dimension $256$.
- **Distillation Teacher Specification:**
  - Teacher model must be loaded from `best_model.pth` and placed strictly in evaluation mode (`teacher.eval()`).
  - All teacher parameters must be frozen:
    $$\forall \theta_t \in \Theta_{\text{teacher}}, \quad \theta_t.\text{requires\_grad} = \text{False}$$
  - Teacher BatchNorm layers must use frozen running statistics (`track_running_stats = False` or eval mode).
- **Feature Normalization for Distillation (Audit C03):**  
  Raw $L_2$ Euclidean distance between unnormalized features is sensitive to vector magnitude scaling. Distillation loss is formulated over **$L_2$-normalized feature vectors** (equivalent to cosine distance):
  $$\hat{h}_{\text{student}} = \frac{h_{\text{student}}}{\| h_{\text{student}} \|_2 + \epsilon}, \quad \hat{h}_{\text{teacher}} = \frac{h_{\text{teacher}}}{\| h_{\text{teacher}} \|_2 + \epsilon} \tag{1}$$
  $$\mathcal{L}_{\text{distill}} = \| \hat{h}_{\text{student}} - \hat{h}_{\text{teacher}} \|_2^2 = 2 - 2 \cdot \cos(h_{\text{student}}, h_{\text{teacher}}) \tag{2}$$
- **Verification Prerequisite Before Training:** Prior to any training run, a unit test must verify that passing identical inputs through student and teacher produces $\mathcal{L}_{\text{distill}} = 0.0$ and cosine similarity $= 1.0$.

### 3.4 Stage 3 & Stage 4 — Species Head, Disease Head & Cascading Error Safeguards (Audit C01, C03)

#### A. Head Definitions
- **Species Head (Stage 3):** Linear($256 \rightarrow 14$) operating on $h$, producing unconditioned species logits $z_{\text{species}} \in \mathbb{R}^{14}$ and probabilities $P(s \mid x) = \operatorname{Softmax}(z_{\text{species}})$.
- **Disease Head (Stage 4):** Linear($256 \rightarrow 38$) operating on $h$, producing unconditioned disease logits $z_{\text{disease}} \in \mathbb{R}^{38}$.

#### B. Species-Conditioned Disease Logits Formulation
Let $M \in \{0, 1\}^{14 \times 38}$ be the binary species-disease incidence matrix, where $M_{s, c} = 1$ if disease $c$ biologically infects species $s$. Because each disease class is biologically host-specific, each column of $M$ has exactly one non-zero entry. Let $s_c$ denote this host species. The species prior for disease $c$ simplifies to $\pi_c(x) = P(s_c \mid x)$.

The conditioned disease logit $\tilde{z}_c$ is defined as:
$$\tilde{z}_c = z_{\text{disease}, c} + \gamma \cdot \log(\max(\pi_c(x), \epsilon)) \tag{3}$$
where $\gamma = 1.0$ (prior weight) and $\epsilon = 10^{-7}$ (numerical clamp).

#### C. Gradient Detachment During Training (Audit C01, C03)
> [!CAUTION]
> **Mandatory Gradient Pathway Separation:**  
> If the species prior were not detached during training, the disease loss gradient $\nabla_{z_{\text{disease}}} \mathcal{L}_{\text{disease}}$ would backpropagate through $\log P(s_c \mid x)$ into the species head and shared backbone, distorting species representations to compensate for disease errors.  
> **Rule:** During training, the species probability vector must be **strictly detached from the computational graph**:
> $$\tilde{z}_c^{\text{train}} = z_{\text{disease}, c} + \gamma \cdot \log(\max(P(s_c \mid x).\operatorname{detach}(), \epsilon)) \tag{4}$$
> This guarantees that disease loss backpropagates exclusively into the disease head and shared backbone, while the species head is supervised solely by $\mathcal{L}_{\text{species}}$.

#### D. Dual-Candidate Conflict Evaluation Mechanism (Audit C01)
To replace the unproven assumption that a single species confidence threshold ($\ge 0.60$) prevents cascading errors, the inference engine implements **Dual-Candidate Evaluation**:
1. **Unconditioned Disease Candidate:**
   $$\hat{y}_{\text{uncond}} = \operatorname{argmax}_{c \in \{1, \dots, 38\}} z_{\text{disease}, c}$$
2. **Conditioned Disease Candidate:**
   $$\hat{y}_{\text{cond}} = \operatorname{argmax}_{c \in \{1, \dots, 38\}} \tilde{z}_c$$
3. **Species Candidate:**
   $$\hat{s} = \operatorname{argmax}_{s \in \{1, \dots, 14\}} z_{\text{species}, s}$$
4. **Species/Disease Disagreement Condition:**
   $$s(\hat{y}_{\text{uncond}}) \neq \hat{s}$$
   where $s(c)$ maps disease class $c$ to its host species.
5. **Conflict Margin ($\Delta_{\text{conflict}}$):**
   When disagreement occurs, evaluate the visual disease evidence margin:
   $$\Delta_{\text{conflict}} = z_{\text{disease}, \hat{y}_{\text{uncond}}} - z_{\text{disease}, \hat{y}_{\text{cond}}}$$
6. **Conflict Resolution Decision Tree:**
   - **Case 1 (Agreement):** If $s(\hat{y}_{\text{uncond}}) = \hat{s}$, both heads agree. Predict $\hat{y}_{\text{cond}}$.
   - **Case 2 (Mild Disagreement):** If $s(\hat{y}_{\text{uncond}}) \neq \hat{s}$ but $\Delta_{\text{conflict}} \le \tau_{\text{conflict}}$ and $P(\hat{s} \mid x) \ge \tau_{\text{species}}$, species evidence dominates. Predict $\hat{y}_{\text{cond}}$.
   - **Case 3 (Severe Conflict):** If $s(\hat{y}_{\text{uncond}}) \neq \hat{s}$ and $\Delta_{\text{conflict}} > \tau_{\text{conflict}}$, disease visual evidence directly conflicts with species classification.  
     **Operational Action:** Quarantine diagnosis and emit `SPECIES_PATHOLOGY_CONFLICT`. Do NOT silently force either prediction.
7. **Empirical Calibration Caveat:** Thresholds $\tau_{\text{conflict}}$, $\tau_{\text{species}}$, and $\gamma$ must be tuned **strictly on the PlantDoc validation partition** ($N \approx 464$). No safeguard can be claimed to eliminate cascading errors without empirical test evidence.

### 3.5 Stage 5 — Decoupled Uncertainty & Rejection Gate
Inference incorporates three independent rejection signals:
1. **Free Energy Score ($E(x)$):**
   $$E(x) = - T \cdot \log \sum_{c=1}^{38} \exp\left( \frac{\tilde{z}_c}{T} \right), \quad T = 1.5 \tag{5}$$
   Score orientation: Lower energy indicates familiar in-distribution patterns; higher energy indicates out-of-distribution or corrupted inputs. Reject if $E(x) > \tau_{\text{energy}}$.
2. **Top-2 Conditioned Margin ($\Delta p$):**
   $$\Delta p = p_{(1)} - p_{(2)}, \quad p = \operatorname{Softmax}(\tilde{z})$$
   Reject if $\Delta p < \tau_{\text{margin}}$ (ambiguous diagnosis).
3. **Species Confidence:**
   Reject if $\max_s P(s \mid x) < \tau_{\text{species}}$.

---

## 4. Loss Formulation & Gradient Correctness (Audit C03)

To ensure that masked samples cannot contribute gradients to unauthorized heads and that batch gradients remain appropriately scaled:

### 4.1 Sample-Level Loss Eligibility Masks
Each training sample $i$ carries three binary flags: $m_{\text{species}}^{(i)}, m_{\text{disease}}^{(i)}, m_{\text{distill}}^{(i)} \in \{0, 1\}$.

### 4.2 Per-Task Loss Normalization
Each task loss is normalized strictly by the number of active, unmasked samples in that batch. If a task has zero active samples in a batch ($\sum m = 0$), its loss is defined as exactly $0.0$:

$$\mathcal{L}_{\text{species}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{species}}^{(i)}} \sum_{i=1}^B m_{\text{species}}^{(i)} \cdot w_{y_s^{(i)}} \cdot \ell_{\text{CE}}(z_{\text{species}}^{(i)}, y_s^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{species}}^{(i)} > 0 \\
0.0 & \text{otherwise}
\end{cases} \tag{6}$$

$$\mathcal{L}_{\text{disease}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{disease}}^{(i)}} \sum_{i=1}^B m_{\text{disease}}^{(i)} \cdot v_{y_d^{(i)}} \cdot \ell_{\text{CE}}(\tilde{z}_{\text{disease}}^{\text{train}, (i)}, y_d^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{disease}}^{(i)} > 0 \\
0.0 & \text{otherwise}
\end{cases} \tag{7}$$

$$\mathcal{L}_{\text{distill}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{distill}}^{(i)}} \sum_{i=1}^B m_{\text{distill}}^{(i)} \cdot \| \hat{h}_{\text{student}}^{(i)} - \hat{h}_{\text{teacher}}^{(i)} \|_2^2 & \text{if } \sum_{i=1}^B m_{\text{distill}}^{(i)} > 0 \\
0.0 & \text{otherwise}
\end{cases} \tag{8}$$

### 4.3 Per-Task Class Weighting
To counter severe class imbalance:
- $w_s$: Class weights for the 14 species classes, computed via inverse effective sample frequency:
  $$w_s = \frac{1 - \beta}{1 - \beta^{N_s}}, \quad \beta = 0.999 \tag{9}$$
  normalized such that $\sum_{s=1}^{14} w_s = 14$.
- $v_c$: Class weights for the 38 disease classes, computed similarly across active disease-supervised samples and normalized such that $\sum_{c=1}^{38} v_c = 38$.

### 4.4 Total Multi-Task Objective
$$\mathcal{L}_{\text{batch}} = \lambda_{\text{species}} \mathcal{L}_{\text{species}} + \lambda_{\text{disease}} \mathcal{L}_{\text{disease}} + \lambda_{\text{distill}} \mathcal{L}_{\text{distill}} \tag{10}$$
Default task weights: $\lambda_{\text{species}} = 1.0, \lambda_{\text{disease}} = 1.0, \lambda_{\text{distill}} = 0.5$.

---

## 5. Operational Dataloader & Sampling Semantics (Audit C04)

### 5.1 Epoch Semantics & Iteration Budget
- **Primary Loop Driver:** PlantVillage training corpus ($N_{\text{PV}} = 37,844$).
- **Batch Size ($B = 32$):** Consists of exactly **$26$ PlantVillage images** and **$6$ PlantDoc images**.
- **`drop_last` Specification:**  
  $$\text{Number of Batches per Epoch} = \left\lfloor \frac{37,844}{26} \right\rfloor = \mathbf{1,455\text{ batches}}$$
  `drop_last = True` is enforced to guarantee invariant batch tensor shapes ($B=32$). The remaining $14$ PlantVillage images ($37,844 - 1,455 \times 26 = 14$) are omitted from that epoch and rotated in subsequent epochs.

### 5.2 Sampling Mechanisms
- **PlantVillage Sampling:** Sampled **without replacement** within each epoch; shuffled at every epoch boundary.
- **PlantDoc Sampling:** Sampled **with replacement** (or via an infinite cycling pseudo-random iterator) across the 1,455 batches.
- **Total PlantDoc Draws per Epoch:**
  $$\text{Draws}_{\text{PD}} = 1,455 \times 6 = \mathbf{8,730\text{ samples}}$$
- **Mean Expected Exposure per PlantDoc Image:**
  $$\text{Exp}_{\text{PD}} = \frac{8,730}{2,318} = \mathbf{3.7662\times \approx 3.77\times \text{ per epoch}}$$
- **Domain Oversampling Multiplier:**
  $$\text{Oversampling Factor} = \frac{6 / 32}{2,318 / (37,844 + 2,318)} = \frac{18.75\%}{5.7716\%} = \mathbf{3.2487\times \approx 3.25\times}$$
  *(Note: This represents the operational sampling allocation. It must not be conflated with guaranteed empirical accuracy or convergence).*

---

## 6. Deterministic Group-Aware Partitioning Algorithm (Audit C02)

To ensure field validation integrity and prevent data leakage between training and validation splits, a deterministic group-aware partitioning algorithm is defined.

```
+---------------------------------------------------------------------------------------------------------+
|                                  GROUP-AWARE SPLIT ALGORITHM (SEED 42)                                  |
|                                                                                                         |
|   Step 1: Compute Exact Cryptographic Hashes (SHA-256) for all 2,318 Active PlantDoc Images.            |
|   Step 2: Compute Perceptual Hashes (pHash) on 32x32 DCT; identify pairs with Hamming Distance <= 4.    |
|   Step 3: Construct Graph G = (V, E) where edges represent exact/perceptual duplicates.                 |
|   Step 4: Extract Connected Components to form Indivisible Duplicate Groups {G_1, G_2, ..., G_k}.        |
|   Step 5: For groups spanning conflicting labels, apply Quarantine Rule.                                |
|   Step 6: Allocate Special Degenerate Classes (Spider Mites N=2 -> 100% Train).                         |
|   Step 7: Execute Seed-42 Stratified Greedy Bin Packing to allocate groups to ~80% Train / ~20% Val.    |
+---------------------------------------------------------------------------------------------------------+
```

### 6.1 Algorithmic Specification
1. **Duplicate Group Construction:**
   - Compute SHA-256 hash for every active image.
   - Compute 64-bit DCT perceptual hash (pHash). Pairs with Hamming distance $\le 4$ form duplicate edges.
   - Compute connected components $G_k \subset \mathcal{D}_{\text{PD}}$. Each group $G_k$ is an indivisible atomic unit. Unique images form singleton groups ($|G_k| = 1$).
2. **Multi-Label Conflict Resolution:**
   If a connected component $G_k$ contains images assigned to multiple distinct folder labels, the group represents an ambiguous labeling conflict and must be quarantined from validation.
3. **Spider Mites Special Allocation ($N = 2$):**
   Both images of `Tomato two spotted spider mites leaf` ($N = 2$) are allocated to the **Training Partition** ($N_{\text{train}} = 2, N_{\text{val}} = 0$).
   > [!WARNING]
   > **Field Validation Limitation:** Spider Mites cannot be validated on PlantDoc field validation data. In-domain validation relies entirely on PlantVillage test ($N = 252$).
4. **Stratified Group-Level Bin Packing (Seed 42):**
   Groups are sorted by class and allocated greedily to achieve:
   - Target Train Allocation: $\sim 1,854$ images ($\sim 80.0\%$).
   - Target Validation Allocation: $\sim 464$ images ($\sim 20.0\%$).
   - Exact integer counts depend on duplicate group sizes and will be determined upon execution under seed `42`.
5. **Split Boundary Protection:**
   - Under no circumstances may images from the same duplicate group span the train/validation boundary.
   - Zero split manifest or dataset modification is executed under this design directive.

---

## 7. Out-of-Distribution (OOD) Validation Design (Audit C05)

### 7.1 Dataset Separation & Specifications
Gate E validation requires three mutually isolated datasets:

```
+---------------------------------------------------------------------------------------------------------+
|                                    OOD DATASET ARCHITECTURE FOR GATE E                                  |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| # | Dataset Designation               | N     | Source & Composition     | Operational Role             |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 1 | OOD Calibration Dataset           | 200   | 50 structural, 50 organic| Calibrate thresholds tau     |
|   | (Held-Out Calibration)            |       | 50 unsupported, 50 blur  | (Never used for reporting)   |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 2 | OOD Final Evaluation Benchmark    | 500   | 150 structural, 100 organ| Gate E pass/fail benchmark   |
|   | (Untouched Held-Out)              |       | 150 unsupp, 100 degraded | (Evaluated exactly once)     |
+---+-----------------------------------+-------+--------------------------+------------------------------+
| 3 | In-Distribution Leaf Retention Set| 500   | 250 PV val leaves +      | Establish 95% TPR threshold  |
|   | (Positive Ground Truth)           |       | 250 PD val leaves        | for FPR95 computation        |
+---+-----------------------------------+-------+--------------------------+------------------------------+
```

### 7.2 Benchmark Acquisition Standards
- **Licensing:** Only open-source permissive licenses (CC0, CC-BY, Open Images, ImageNet-OOD subsets).
- **Deduplication:** Perceptual hash Hamming distance $> 10$ and unique SHA-256 against all PlantVillage and PlantDoc images.
- **Checksum Integrity:** Manifest containing image paths and SHA-256 hashes must be serialized and frozen.

### 7.3 Metrics & Rejection Taxonomy
- **Score Function:** Free energy $E(x) = -T \cdot \log \sum_c \exp(\tilde{z}_c / T)$ ($T = 1.5$). Score orientation: lower energy = in-distribution; higher energy = out-of-distribution.
- **$\text{FPR}_{95}$:** False positive rate on negative OOD images when decision threshold $\tau_{\text{energy}}$ retains $95\%$ of true leaves in the positive retention set.
- **AUROC & Confidence Intervals:** AUROC computed using $E(x)$, with bootstrap $95\%$ confidence intervals ($B = 1,000$ iterations).
- **Three-Tier Rejection Taxonomy:**
  1. *Non-Plant Rejection:* Man-made artifacts and organic non-plant distractors.
  2. *Unsupported Botanical Rejection:* Weeds, turf grass, forest trees outside the 14 supported species.
  3. *Poor Quality Rejection:* Extreme blur, sensor washout, and pitch-black frames.

> [!CAUTION]
> **GATE E STATUS: STRICTLY BLOCKED**  
> Neither the 200-image calibration set nor the 500-image benchmark currently exists locally. Gate E cannot be evaluated and is formally classified as **BLOCKED** until data ingestion is authorized and completed.

---

## 8. Complete Metric Formulations & Class Eligibility (Audit C07)

Every reported evaluation metric must use explicit mathematical formulations, defined denominators, and transparent rejection accounting.

### 8.1 Disease Macro-F1 on PlantDoc
Only **15 disease classes** have verified, explicit disease ground-truth in PlantDoc. Two distinct metrics must be reported:
1. **15-Class Represented Disease Macro-F1:**
   $$\text{Macro-F1}_{15} = \frac{1}{15} \sum_{c \in \mathcal{C}_{\text{represented}}} \text{F1}_c, \quad \mathcal{C}_{\text{represented}} = \text{15 explicit field disease classes} \tag{11}$$
2. **38-Class Full Taxonomy Disease Macro-F1:**
   If evaluated across all 38 production classes, absent classes have $0$ ground-truth instances. The report must state whether absent classes are omitted from the unweighted average or treated as undefined.

### 8.2 Species Macro-F1 on PlantDoc (13 Represented Species)
Orange (*Citrus sinensis*) has $0$ images in PlantDoc train and test.
$$\text{Macro-F1}_{\text{species, PD}} = \frac{1}{13} \sum_{s \in \mathcal{S}_{\text{represented}}} \text{F1}_s, \quad \mathcal{S}_{\text{represented}} = \mathcal{S}_{14} \setminus \{\text{Orange}\} \tag{12}$$
Orange is explicitly excluded from the denominator to prevent $0/0$ undefined recall distortion.

### 8.3 Rejection Accounting in Metrics
- **Population Accuracy & Macro-F1:**  
  Every rejected sample $i$ with ground truth $y_i$ is treated as a **False Negative** for class $y_i$ ($0$ True Positives). Rejection never removes a difficult sample from the denominator:
  $$\text{Acc}_{\text{pop}} = \frac{1}{N_{\text{total}}} \sum_{i=1}^{N_{\text{total}}} \mathbf{1}(\hat{y}_i = y_i \land \text{accepted}_i) \tag{13}$$
- **Selective Accuracy on Accepted:**
  $$\text{Acc}_{\text{sel}} = \frac{1}{N_{\text{accepted}}} \sum_{i \in \text{Accepted}} \mathbf{1}(\hat{y}_i = y_i) \tag{14}$$
- **Coverage & Rejection Rates:**
  $$\text{Coverage} = \frac{N_{\text{accepted}}}{N_{\text{total}}}, \quad \text{Rejection Rate} = \frac{N_{\text{rejected}}}{N_{\text{total}}} = 1.0 - \text{Coverage} \tag{15}$$

### 8.4 Cross-Species & Joint Accuracy Metrics
- **Cross-Species Diagnosis Error Rate:**
  Evaluated across all accepted field samples:
  $$\text{Error}_{\text{cross-species}} = \frac{\sum_{i \in \text{Accepted}} \mathbf{1}(s(\hat{y}_i) \neq s(y_i))}{N_{\text{accepted}}} \tag{16}$$
- **End-to-End Joint Accuracy:**
  $$\text{Acc}_{\text{joint, pop}} = \frac{1}{N_{\text{total}}} \sum_{i=1}^{N_{\text{total}}} \mathbf{1}(\hat{s}_i = s_i^* \land \hat{y}_i = y_i^* \land \text{accepted}_i) \tag{17}$$
- **Conditional Disease Accuracy:**
  $$\text{Acc}_{\text{disease} \mid \text{species}} = \frac{\sum_{i \in \text{Accepted}, \hat{s}_i = s_i^*} \mathbf{1}(\hat{y}_i = y_i^*)}{\sum_{i \in \text{Accepted}, \hat{s}_i = s_i^*} 1} \tag{18}$$

---

## 9. Comprehensive Promotion Gates A through F (Audit C10)

A candidate model must satisfy **all six promotion gates sequentially**. Failure at any single gate results in immediate rejection of the candidate checkpoint.

| Gate | Target Dataset | Exact Denominator ($N$) | Metric Definition | Numerical Pass Threshold | Evidence Artifact Path | Failure Condition & Consequence | Availability Status | Independent Review Requirement |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **A** | Active Split Manifests | $N_{\text{PV}} = 54,094$<br>$N_{\text{PD}} = 2,554$ | Deterministic hash verification; zero duplicate leakage; loss mask counts. | SHA-256 match; Duplicate leakage $= 0$; $1,014$ PD train samples masked ($m_{\text{disease}} = 0$). | `ml/data/metadata/hierarchical_split_manifest.csv` | Any duplicate cross-split leakage or unmasked ambiguous folder triggers **IMMEDIATE HALT**. | Available upon split generation | Checksum verification by independent auditor. |
| **B** | PlantDoc Field Validation Partition | $N \approx 464$ (exact count via seed 42) | Top-1 Species Accuracy; 13-Species Macro-F1 (Eq. 12); Min Per-Species Recall. | Top-1 Acc $\ge 85.0\%$; Macro-F1 $\ge 0.800$; Min recall $\ge 60.0\%$ (13 species). | `experiments/eval/candidate_val_species_report.json` | Macro-F1 $< 0.800$ or any represented species recall $< 60\%$ triggers **REJECTION**. | Available upon validation split generation | Confusion matrix inspection across 13 classes. |
| **C** | PlantDoc Official Held-Out Test | $N = 236$ | Population Exact Disease Accuracy (Eq. 13); 15-Class Disease Macro-F1; Cross-Species Error (Eq. 16). | Population Acc $\ge 13.81\%$ ($+10.0\%$ over baseline $3.81\%$); Macro-F1 $\ge 0.2500$; Cross-species error $\le 5.0\%$. | `experiments/eval/candidate_plantdoc_test_report.json` | Failure to achieve $\ge 13.81\%$ accuracy or cross-species error $> 5.0\%$ triggers **REJECTION**. | Available (Test images frozen on disk) | Single-run evaluation under frozen script; human sign-off. |
| **D** | PlantVillage Official Held-Out Test | $N = 8,123$ | In-domain un-gated test accuracy; 38-Class Macro-F1; Max Class Recall Drop. | Un-gated Acc $\ge 98.53\%$ (drop $\le 1.0\%$ from $99.53\%$); Macro-F1 $\ge 0.9850$; Max recall drop $\le 5.0\%$. | `experiments/eval/candidate_plantvillage_test_report.json` | Drop $> 1.0\%$ in overall accuracy or $> 5.0\%$ recall on any class triggers **REJECTION**. | Available (Test images frozen on disk) | Verify against baseline artifact `internal_test_metrics.json`. |
| **E** | Untouched OOD Benchmark | $N_{\text{OOD}} = 500$<br>$N_{\text{in-dist}} = 500$ | False Positive Rate at $95\%$ TPR ($\text{FPR}_{95}$); Max High-Confidence Synthetic Acceptances. | $\text{FPR}_{95} \le 10.0\%$; Zero synthetic non-plants accepted with confidence $\ge 80\%$. | `experiments/eval/candidate_ood_benchmark_report.json` | $\text{FPR}_{95} > 10.0\%$ or high-confidence non-plant acceptance triggers **REJECTION**. | **BLOCKED** (OOD data missing locally) | Authorization blocked until benchmark dataset is assembled. |
| **F** | All Evaluation Artifacts & Weights | Complete Pipeline | Bit-for-bit weight preservation; Single evaluation run log; Cryptographic hash check. | Candidate SHA-256 recorded; Production SHA-256 unchanged; Written human sign-off. | `experiments/eval/audit_promotion_signoff.md` | Missing artifact or hash mismatch prohibits deployment. | Available at completion | Mandatory independent audit report and sign-off. |

---

## 10. Catastrophic Forgetting Safeguards & Layer Freezing

To safeguard the baseline in-domain capability ($99.53\%$ accuracy, $99.39\%$ un-gated macro-F1):
1. **Continuous In-Domain Gradient Replay:** Every batch contains $26$ PlantVillage images ($81.25\%$).
2. **Staged Layer Freezing:**
   - *Phase A (Epochs 1–5):* Conv Stem, Multi-Scale block, and Stage 1 are strictly frozen (`requires_grad = False`). Only Stage 2, Stage 3, and heads train.
   - *Phase B (Epochs 6–20):* Stage 1, 2, and 3 unfreeze with differential learning rates ($\text{lr}_{\text{backbone}} \le 10^{-5}$, $\text{lr}_{\text{heads}} = 10^{-3}$). Conv stem remains permanently frozen.
3. **Feature Distillation Regularization:** $\mathcal{L}_{\text{distill}}$ penalizes feature drift on PlantVillage samples with weight $\lambda_{\text{distill}} = 0.5$.
4. **Early Stopping Guardrail:** Monitor PlantVillage validation macro-F1 every epoch; abort if it drops by $> 1.0\%$ below $0.996$.

---

## 11. Fail-Closed Decision Resolution Hierarchy

When field imagery produces conflicting signals, the system enforces a fail-closed decision sequence:

```
+---------------------------------------------------------------------------------------------------------+
|                               FAIL-CLOSED DECISION RESOLUTION TREE                                      |
+---+------------------------------------+--------------------------+-------------------------------------+
| # | Encountered Condition              | System Operational Action| Emitted User Status                 |
+---+------------------------------------+--------------------------+-------------------------------------+
| 1 | Stage 1 foliage coverage < 15%     | Halt pipeline            | UNCERTAIN_BOTANICAL_EVIDENCE        |
| 2 | Stage 1 Laplacian variance < 20.0  | Halt pipeline            | POOR_IMAGE_QUALITY (BLUR)           |
| 3 | Stage 3 species confidence < 0.60  | Quarantine diagnosis     | UNCERTAIN_SPECIES                   |
| 4 | Species/Disease Conflict Margin > tau | Quarantine diagnosis   | SPECIES_PATHOLOGY_CONFLICT          |
| 5 | Stage 5 free energy E(x) > tau     | Quarantine diagnosis     | OUT_OF_DISTRIBUTION                 |
| 6 | Overlapping multi-crop foliage     | Quarantine diagnosis     | UNCERTAIN_MULTI_LEAF_SCENE          |
| 7 | Severe foliar damage / necrosis    | Quarantine diagnosis     | UNCERTAIN_PATHOLOGY_COMPLEX         |
| 8 | Condition unsupported in taxonomy  | Suppress candidate head  | UNSUPPORTED_CONDITION               |
+---+------------------------------------+--------------------------+-------------------------------------+
```

*Mandatory Policy:* The application must never emit a fallback diagnosis (e.g. Tomato Early Blight) when evidence is ambiguous or conflicting.

---

## 12. Final Governance Assessment & Protocol Readiness

In strict compliance with directive `FG-HIERARCHICAL-PROTOCOL-REVISION-002`, this document is finalized as:

# **REVISED PROTOCOL V1.2 APPROVED FOR GOVERNANCE REVIEW**

### Summary of Status:
- **Protocol Version:** `1.2.0-FINAL-DESIGN`
- **Training Authorization:** **STRICTLY NOT AUTHORIZED.**
- **Implementation Authorization:** **STRICTLY NOT AUTHORIZED.**
- **Production Checkpoint:** Preserved and protected (`best_model.pth`, SHA-256: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`).
- **Audit Findings Reconciled:** All items C01 through C10 are fully incorporated.
- **Gate E Status:** Formally documented as **BLOCKED** pending curation and verification of the 500-image OOD benchmark under a future authorized directive.
