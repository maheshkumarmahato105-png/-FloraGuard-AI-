# FG-HIERARCHICAL-TRAINING-PROTOCOL-V1-1: Controlled Hierarchical Training Protocol Design (Revised v1.1.0)

**Project:** FloraGuard AI  
**Directive ID:** `FG-HIERARCHICAL-PROTOCOL-REVISION-001`  
**Supercedes:** `FG-HIERARCHICAL-TRAINING-PROTOCOL-001` (v1.0.0-PROPOSAL)  
**Audit Baseline:** `FG-HIERARCHICAL-PROTOCOL-AUDIT-001` (`FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md`)  
**Protocol Version:** `1.1.0-REVISED`  
**Date:** 2026-11-25  
**Protocol Status:** **NOT AUTHORIZED FOR EXECUTION — DESIGN AND GOVERNANCE SPECIFICATION ONLY**  
**Protected Production Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Expected Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`  
**Deliverable Path:** `experiments/FG-HIERARCHICAL-PROTOCOL-REVISION-001/FG_HIERARCHICAL_TRAINING_PROTOCOL_V1_1.md`  

---

## 1. Strict Governance and Execution Boundaries

This document defines the revised, mathematically reconciled engineering protocol and validation harness for future hierarchical model training designed to eliminate laboratory-to-field generalization collapse in FloraGuard AI.

### 1.1 Strict Negative Execution Boundaries
Under directive `FG-HIERARCHICAL-PROTOCOL-REVISION-001`, the following boundaries are **strictly binding and non-negotiable**:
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
|   REVISED SPEC (v1.1)  ==>>  HUMAN REVIEW  ==>>  EXPLICIT SIGN-OFF  ==>>  ISOLATED PILOT (NOT PROD)     |
|     [Current Stage]            [Pending]             [Blocked]                   [Blocked]              |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Verified Baseline Evidence & Dataset Reconciliation

Every architectural and procedural parameter in this revised protocol is grounded in verified empirical findings from audits `FG-LOCAL-DIAG-001`, `FG-MODEL-AUDIT-001`, `Exp-7`, `Exp-8`, `Exp-9`, `Exp-10`, `FG-ROI-EXPERIMENT-001`, `FG-FIELD-ROOT-CAUSE-002`, `FG-TRAINING-READINESS-003`, and `FG-HIERARCHICAL-PROTOCOL-AUDIT-001`.

### 2.1 Production Baseline Metrics
- **Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
- **Verified SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (Confirmed bit-for-bit intact).
- **Architecture:** `agrivision_cnn` ($2,876,168$ parameters, $70$ weight tensors).
- **Checkpoint Epoch:** Epoch 26 (`best_val_loss = 0.014299`, `best_val_macro_f1 = 0.996081` on PlantVillage Validation Split $N = 8,127$).
- **In-Domain Test Performance (PlantVillage Held-Out Test, $N = 8,123$):** Overall exact accuracy = **$99.53\%$**, macro-F1 = **$0.9976$**.
- **Field Test Performance (PlantDoc Official Test, $N = 236$):** Overall exact population accuracy = **$3.81\%$** ($9/236$).
- **Field Benchmark Performance (PlantDoc Full Mapped, $N = 2,554$):** Accuracy = **$9.24\%$**.
- **Model Overconfidence on Field Errors:** Median confidence = **$90.37\%$**; $50.8\%$ of errors have confidence $\ge 90\%$.

> [!NOTE]
> **Baseline Split Reconciliation (Audit Finding R09):**  
> Checkpoint metadata records `best_val_macro_f1: 0.996081` ($99.61\%$) evaluated on the **PlantVillage Validation Split ($N = 8,127$)** at Epoch 26. The evaluation report records `Macro-F1: 0.9976` evaluated on the **PlantVillage Held-Out Test Split ($N = 8,123$)**. These are two distinct splits from the $54,094$-image active corpus and represent consistent, non-conflicting measurements.

### 2.2 Reconciled Dataset Availability
- **PlantVillage on Disk ($54,381$ files):**
  - Training split: **$37,844$ active images** across 38 classes.
  - Validation split: **$8,127$ active images**.
  - Held-out test split: **$8,123$ active images** (Strictly protected; never exposed during training).
  - Excluded exact duplicates: $287$ images.
  - Total active in manifest: $54,094$ images ($37,844 + 8,127 + 8,123 = 54,094$).
- **PlantDoc on Disk ($2,573$ files):**
  - `train/` subdirectory: **$2,336$ images** on disk across 28 folders.
  - Manifest active training images: **$2,318$ images** ($2,336 - 17\text{ duplicate exclusions} - 1\text{ corrupt quarantine} = 2,318$).
  - `test/` subdirectory: **$236$ official test images** across 27 folders (Strictly protected; never exposed during training).
  - Root directory banner: $1$ image (`PlantDoc_Examples.png`, quarantined).
  - Total active in manifest: $2,554$ images ($2,318 + 236 = 2,554$).

### 2.3 Master Reconciled PlantDoc Training Inventory (Audit Finding R01)
Protocol v1.0.0 contained an arithmetic double-count ($1,306 + 756 + 256 + 2 = 2,320 \neq 2,318$) because the 16 explicit disease folders ($N = 1,306$) already included `Tomato two spotted spider mites leaf` ($N = 2$). The rigorous, reconciled partition across all 28 training folders is specified below:

| Category Group | Folder Count | Active Images | % of Active Train | Loss Supervision Masks | Biological & Label Characteristics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Explicit Disease (Excluding Spider Mites)** | 15 | **$1,304$** | $56.26\%$ | $m_{\text{species}} = 1.0, m_{\text{disease}} = 1.0$ | Biologically explicit pathology; 1-to-1 mapped to production disease classes. |
| **Degenerate Spider Mites** | 1 | **$2$** | $0.09\%$ | $m_{\text{species}} = 1.0, \mathbf{m_{\text{disease}} = 0.0}$ | Tomato host verified. Sample size $N = 2$ is statistically degenerate to supervise 256-dim disease subspace. |
| **Species-Only Folders** | 10 | **$756$** | $32.61\%$ | $m_{\text{species}} = 1.0, \mathbf{m_{\text{disease}} = 0.0}$ | Host species verified; health status unverified ($>48\%$ show visible necrosis/chlorosis). Masked from disease head. |
| **Ambiguous Disease Folders** | 2 | **$256$** | $11.04\%$ | $m_{\text{species}} = 1.0, \mathbf{m_{\text{disease}} = 0.0}$ | `Corn leaf blight` ($N=178$) and `Apple rust leaf` ($N=78$) conflate distinct pathogen species. Masked from disease head. |
| **Total Active PlantDoc Train** | **28** | **$2,318$** | **$100.00\%$** | — | **$1,304 + 2 + 756 + 256 = \mathbf{2,318}$** (Zero discrepancy). |

---

## 3. Exact Model Architecture Design

The model is a **Shared-Backbone Multi-Task Hierarchical Classifier** with soft prior masking and decoupled uncertainty estimation.

```
+---------------------------------------------------------------------------------------------------------+
|                               PROPOSED HIERARCHICAL CLASSIFIER ARCHITECTURE                             |
|                                                                                                         |
|   Input Image x in R^(3 x 224 x 224)                                                                    |
|         |                                                                                               |
|         v                                                                                               |
|   +-------------------------------------------------------------------+                                 |
|   | STAGE 1: Botanical Verification Pre-Filter (Heuristic)            |                                 |
|   | (HSV Vegetation Coverage + Edge Density + Energy OOD Pre-filter)  |                                 |
|   +-------------------------------------------------------------------+                                 |
|            /                                           \                                                |
|     [NON_PLANT / POOR_QUALITY]                  [PROVISIONAL_PLANT]                                     |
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
|                 | P(Species s | x) via Softmax         |   | Masked Logits: z~_c via Eq. (2)      |     |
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

### 3.1 Stage 1 — Botanical Image Verification (Provisional Heuristic Filter)
- **Status Classification (Audit Finding R06):** Stage 1 is formally classified as a **provisional heuristic pre-filter**, NOT a certified botanical detector. Color and edge thresholds provide coarse sanity checking but cannot reliably reject non-plant green objects (e.g. green fabric, plastic, turf).
- **Separated Filter Outcomes:**
  1. `VERIFIED_PLANT`: Foliage area $\ge 15\%$, edge sharpness within operational range ($20.0 \le \operatorname{Var}(\text{Laplacian}) \le 1200.0$).
  2. `NON_PLANT`: Architecture, vehicles, furniture, animals, screenshots ($0\%$ vegetation response).
  3. `POOR_IMAGE_QUALITY`: Extreme motion blur ($\operatorname{Var}(\text{Laplacian}) < 20.0$), extreme underexposure ($V_{\text{mean}} < 25$), or severe saturation ($V_{\text{mean}} > 245$).
  4. `UNCERTAIN`: Mixed scenes where background clutter dominates foliage ($< 15\%$ foliage coverage).
  5. `VERIFICATION_UNAVAILABLE`: Corrupted payload or decode failure.
- **Future Mandate:** Stage 1 must be replaced in a future authorized directive by a lightweight, trained binary botanical classifier (e.g., MobileNetV4-Small trained on ImageNet non-plants vs. botanical datasets).

### 3.2 Stage 2 — Shared Feature Backbone (AgriVision-CNN)
- **Architecture:** Reuses the verified `AgriVision-CNN` topology:
  - Conv Stem: Conv2d($3 \rightarrow 32$, $3\times 3$, stride 2) + BatchNorm + ReLU.
  - Multi-Scale Inception Block: Parallel $3\times 3$ ($32\text{ch}$) and $5\times 5$ ($32\text{ch}$) convolutions with $1\times 1$ projection $\rightarrow 64\text{ch}$.
  - Residual Stages: 3 stages with Squeeze-and-Excitation (SE) attention ($64\text{ch} \rightarrow 128\text{ch} \rightarrow 256\text{ch}$).
  - Global Average Pooling: AdaptiveAvgPool2d(($1, 1$)) producing representation vector $h \in \mathbb{R}^{256}$.
- **Initialization & Layer Staging:**
  - Initialized directly from `best_model.pth`.
  - **Phase A (Initial 5 Epochs):** Conv Stem, Multi-Scale block, and Stage 1 are strictly frozen (`requires_grad = False`). Only Stage 2, Stage 3, and classification heads train.
  - **Phase B (Subsequent Fine-Tuning):** Stages 1–3 unfreeze with differential learning rates ($\text{lr}_{\text{backbone}} \le 10^{-5}$, $\text{lr}_{\text{heads}} = 10^{-3}$). Conv stem remains permanently frozen.

### 3.3 Stage 3 — 14-Class Species Identification Head
- **Architecture:** Linear($256 \rightarrow 14$) operating on the shared embedding $h$:
  $$z_{\text{species}} = W_{\text{species}} h + b_{\text{species}}, \quad W_{\text{species}} \in \mathbb{R}^{14 \times 256}, \; b_{\text{species}} \in \mathbb{R}^{14} \tag{1}$$
- **Full Taxonomy ($S = 14$ Species):**
  1. Apple, 2. Blueberry, 3. Cherry, 4. Corn (Maize), 5. Grape, 6. Orange (Citrus), 7. Peach, 8. Pepper (Bell), 9. Potato, 10. Raspberry, 11. Soybean, 12. Squash, 13. Strawberry, 14. Tomato.
- **Species Loss:** Multi-class cross-entropy computed strictly over valid samples where $m_{\text{species}} = 1.0$.

### 3.4 Stage 4 — Species-Conditioned Disease Head & Cascading Safeguards (Audit Finding R06)
- **Formulation:** Let $z_{\text{disease}} \in \mathbb{R}^{38}$ be the unconditioned disease logits from Linear($256 \rightarrow 38$).
  Let $P(s \mid x) \in [0, 1]^{14}$ be the predicted species probabilities from Stage 3:
  $$P(s \mid x) = \frac{\exp(z_{\text{species}, s})}{\sum_{j=1}^{14} \exp(z_{\text{species}, j})}$$
  Let $M \in \{0, 1\}^{14 \times 38}$ be the binary species-disease incidence matrix where $M_{s, c} = 1$ if and only if disease class $c$ infects species $s$.
  Because each of the 38 production disease classes is biologically specific to exactly one plant species, $\sum_{s=1}^{14} M_{s,c} = 1$. Let $s_c$ denote this unique host species. The species prior for disease class $c$ simplifies to:
  $$\pi_c(x) = \sum_{s=1}^{14} P(s \mid x) M_{s, c} = P(s_c \mid x)$$
  The species-conditioned disease logit $\tilde{z}_c$ is:
  $$\tilde{z}_c = z_{\text{disease}, c} + \gamma \cdot \log(\max(P(s_c \mid x), \epsilon)) \tag{2}$$
  where $\gamma = 1.0$ (prior weight) and $\epsilon = 10^{-7}$ (numerical stability clamp).

> [!IMPORTANT]
> **Audit Reconciliation of Logit Penalties (Audit Finding R06):**  
> Protocol v1.0.0 claimed a fixed "$-4.6$ logit penalty". Mathematical audit reveals that the actual penalty ranges from $-4.605$ to $-16.118$:
> - If residual mass $0.01$ is concentrated on a single incorrect species: $\log(0.01) \approx -4.605$.
> - If residual mass $0.01$ is distributed across 13 alternative species: $\log(0.01/13) \approx -7.170$.
> - If species probability drops below $\epsilon$: clamped at $\log(10^{-7}) = -16.118$.

- **Cascading Error Safeguard (Audit Finding R06):**
  If Stage 3 species confidence is ambiguous ($\max_s P(s \mid x) < \tau_{\text{species}} = 0.60$), **the disease head is suppressed**. The pipeline halts and emits `UNCERTAIN_SPECIES`. This prevents false confident species predictions from propagating $-16.1$ penalties that zero out the true disease candidate.

### 3.5 Stage 5 — Independent Multi-Signal Uncertainty and Rejection Gate
To prevent overconfidence on out-of-domain images, Stage 5 enforces a triple-signal rejection gate:
1. **Free Energy Score ($E(x)$):**
   $$E(x) = - T \cdot \log \sum_{c=1}^{38} \exp\left( \frac{\tilde{z}_c}{T} \right), \quad T = 1.5 \tag{3}$$
   If $E(x) > \tau_{\text{energy}}$, the input is out-of-distribution (unfamiliar background, non-plant, or distorted foliage).
2. **Top-2 Conditioned Margin ($\Delta p$):**
   $$\Delta p = p_{(1)} - p_{(2)}$$
   where $p = \operatorname{Softmax}(\tilde{z})$. If $\Delta p < \tau_{\text{margin}}$, diagnosis is ambiguous between competing conditions.
3. **Species Confidence ($P(s^* \mid x)$):**
   If $\max_s P(s \mid x) < \tau_{\text{species}} = 0.60$, species resolution is uncalibrated.
4. **Rejection Rule:**
   $$\text{Decision} = \begin{cases} 
   \text{REJECT (UNCERTAIN)} & \text{if } E(x) > \tau_{\text{energy}} \text{ or } \Delta p < \tau_{\text{margin}} \text{ or } \max_s P(s \mid x) < \tau_{\text{species}} \\
   \text{ACCEPT (DIAGNOSIS)} & \text{otherwise}
   \end{cases} \tag{4}$$
   *Governing Constraint:* All thresholds $\tau_{\text{energy}}$, $\tau_{\text{margin}}$, and $\tau_{\text{species}}$ must be calibrated exclusively on the **PlantDoc validation partition** ($N = 464$). Test sets must never be consulted during calibration.

---

## 4. Exact Dataset Supervision and Loss Masking

Supervised training on unverified or conflated disease folders causes severe label poisoning. Loss masking enforces strict biological safety.

### 4.1 Sample-Level Loss Eligibility Rules
Every training sample $i$ carries three independent binary masks:
- $m_{\text{species}}^{(i)} \in \{0, 1\}$: Authorizes gradient descent into Stage 3 Species Head.
- $m_{\text{disease}}^{(i)} \in \{0, 1\}$: Authorizes gradient descent into Stage 4 Disease Head.
- $m_{\text{distill}}^{(i)} \in \{0, 1\}$: Authorizes feature distillation from the frozen production checkpoint.

### 4.2 Complete Sample Eligibility Matrix (Audit Finding R01)

| Dataset Group | Subsets Included | Active Sample Count | Species Loss Mask ($m_{\text{species}}$) | Disease Loss Mask ($m_{\text{disease}}$) | Distillation Mask ($m_{\text{distill}}$) | Governing Rationale & Label Safety Constraint |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **PlantVillage Train** | All 38 classes | $37,844$ | **1.0** | **1.0** | **1.0** | Fully verified laboratory ground truth; supervises species, disease, and teacher distillation. |
| **PlantDoc Explicit Disease** | 15 verified disease folders | $1,304$ | **1.0** | **1.0** | **0.0** | Biologically unambiguous pathology; supervises species and disease. Distillation disabled (teacher uncalibrated on field). |
| **PlantDoc Degenerate Spider Mites** | `Tomato two spotted spider mites` | $2$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Tomato host verified. Sample size $N = 2$ is statistically degenerate; zero disease loss prevents severe overfitting. |
| **PlantDoc Species-Only** | 10 folders (`Apple leaf`, `Peach leaf`, etc.) | $756$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Host species verified; **disease status unverified** ($>48\%$ show visible necrosis/chlorosis). Zero disease loss prevents label poisoning. |
| **PlantDoc Ambiguous Blight** | `Corn leaf blight` | $178$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Conflates Northern, Southern, and Anthracnose blights. Safe for Corn species; masked from Northern Blight disease head. |
| **PlantDoc Taxonomic Rust** | `Apple rust leaf` | $78$ | **1.0** | **0.0 (MANDATORY)** | **0.0** | Covers multiple *Gymnosporangium* rust species. Safe for Apple species; masked from Cedar Apple Rust disease head. |
| **Quarantined Corrupt** | `cropped-symptom_potato_late_blight.jpg` | $1$ | **0.0** | **0.0** | **0.0** | Corrupt/truncated file; completely excluded from dataloader. |
| **Quarantined Duplicates** | 17 byte-level duplicates in PlantDoc | $17$ | **0.0** | **0.0** | **0.0** | Excluded to prevent data leakage and memorization. |
| **PlantVillage Test** | Official held-out test split | $8,123$ | **0.0** | **0.0** | **0.0** | **STRICTLY PROTECTED:** Zero exposure during training or model selection. |
| **PlantDoc Official Test** | Official held-out test split | $236$ | **0.0** | **0.0** | **0.0** | **STRICTLY PROTECTED:** Zero exposure during training or model selection. |

### 4.3 Total Effective Supervised Training Sample Counts (Audit Finding R01)
- **Total Active Training Images:** $37,844\text{ (PV)} + 2,318\text{ (PD)} = \mathbf{40,162\text{ images}}$.
- **Total Samples Supervising Species Head ($m_{\text{species}} = 1.0$):**  
  $$37,844\text{ (PV)} + 1,304\text{ (PD Exp)} + 2\text{ (Spider Mites)} + 756\text{ (PD Spec)} + 178\text{ (Corn Blight)} + 78\text{ (Apple Rust)} = \mathbf{40,162\text{ images}}$$
- **Total Samples Supervising Disease Head ($m_{\text{disease}} = 1.0$):**  
  $$37,844\text{ (PV)} + 1,304\text{ (PD Exp)} = \mathbf{39,148\text{ images}}$$
  *(Note: Exactly $1,014$ PlantDoc images are masked out of disease loss: $2\text{ Spider Mites} + 756\text{ Species-Only} + 178\text{ Corn Blight} + 78\text{ Apple Rust} = \mathbf{1,014\text{ images}}$).*

---

## 5. Domain Sampling & Loss Normalization Mathematics

### 5.1 Rejection of 50/50 Domain Sampling
A naive $50\%$ PlantVillage / $50\%$ PlantDoc batch ratio forces the $2,318$ PlantDoc images to be exposed $\mathbf{16.326\times}$ per epoch ($37,844 / 16 = 2,365.25\text{ steps} \rightarrow 2,365.25 \times 16 = 37,844\text{ draws} \rightarrow 37,844 / 2,318 = 16.326\times$). This causes rapid catastrophic memorization of static field backgrounds and small classes.

### 5.2 Corrected Sampling Mathematics (Audit Finding R02)
- **Natural Dataset Proportions:**
  $$\text{Prop}(\text{PV}) = \frac{37,844}{40,162} = 94.2284\%, \quad \text{Prop}(\text{PD}) = \frac{2,318}{40,162} = 5.7716\%$$
- **Temperature-Scaled Sampling ($\alpha = 0.5$, Square-Root Scaling):**
  $$P(\text{PD}) = \frac{\sqrt{N_{\text{PD}}}}{\sqrt{N_{\text{PV}}} + \sqrt{N_{\text{PD}}}} = \frac{\sqrt{2318}}{\sqrt{37844} + \sqrt{2318}} = \frac{48.1456}{194.5353 + 48.1456} = \mathbf{19.839\% \approx 19.84\%}$$
  $$P(\text{PV}) = 1.0 - P(\text{PD}) = \mathbf{80.161\% \approx 80.16\%}$$
- **Batch Allocation (Batch Size $B = 32$):**
  $$\text{Target PD samples per batch} = 0.19839 \times 32 = 6.348 \approx \mathbf{6\text{ images}} \quad (18.75\%)$$
  $$\text{Target PV samples per batch} = 32 - 6 = \mathbf{26\text{ images}} \quad (81.25\%)$$
- **Corrected Domain Oversampling Multiplier (Audit Finding R02):**
  $$\text{Oversampling Factor} = \frac{\text{Batch Batch Allocation}}{\text{Natural Dataset Proportion}} = \frac{18.75\%}{5.7716\%} = \mathbf{3.2487\times \approx 3.25\times}$$
  *(Correction: Protocol v1.0.0 claimed "$\sim 4\times$ boost", which overstated the true multiplier by $+23.1\%$).*
- **Epoch Exposure Derivation:**
  Defining 1 epoch as 1 complete pass over PlantVillage ($37,844 / 26 = 1,455.54 \approx 1,456\text{ steps}$):
  $$\text{Total PlantDoc draws per epoch} = 1,455.54 \times 6 = 8,733.24\text{ samples}$$
  $$\text{Mean exposures per PlantDoc image} = \frac{8,733.24}{2,318} = \mathbf{3.7676\times \approx 3.77\times \text{ per epoch}}$$
  This remains strictly within the target $3\text{--}4\times$ exposure window, providing adequate domain adaptation without background memorization.

### 5.3 Corrected Batch Loss Equations & Denominators (Audit Finding R07)
Dividing masked loss sums by full batch size $B = 32$ creates artificially diluted gradients when samples are masked. The revised formulation normalizes strictly over the **number of valid, unmasked samples** in each batch:

$$\mathcal{L}_{\text{species}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{species}}^{(i)}} \sum_{i=1}^B m_{\text{species}}^{(i)} \ell_{\text{CE}}(z_{\text{species}}^{(i)}, y_s^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{species}}^{(i)} > 0 \\
0 & \text{otherwise}
\end{cases} \tag{5}$$

$$\mathcal{L}_{\text{disease}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{disease}}^{(i)}} \sum_{i=1}^B m_{\text{disease}}^{(i)} \ell_{\text{CE}}(\tilde{z}_{\text{disease}}^{(i)}, y_d^{(i)}) & \text{if } \sum_{i=1}^B m_{\text{disease}}^{(i)} > 0 \\
0 & \text{otherwise}
\end{cases} \tag{6}$$

$$\mathcal{L}_{\text{distill}} = \begin{cases} 
\frac{1}{\sum_{i=1}^B m_{\text{distill}}^{(i)}} \sum_{i=1}^B m_{\text{distill}}^{(i)} \| h_{\text{student}}^{(i)} - h_{\text{teacher}}^{(i)} \|_2^2 & \text{if } \sum_{i=1}^B m_{\text{distill}}^{(i)} > 0 \\
0 & \text{otherwise}
\end{cases} \tag{7}$$

$$\mathcal{L}_{\text{batch}} = \mathcal{L}_{\text{species}} + \mathcal{L}_{\text{disease}} + \lambda_{\text{distill}} \mathcal{L}_{\text{distill}} \tag{8}$$
where $\lambda_{\text{distill}} = 0.5$.

---

## 6. Training and Validation Split Design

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
|           +-- Stratified Train Split (~80%):    1,854 Images (Used for training)                        |
|           +-- Stratified Val Split (~20%):        464 Images (Used for field model selection)           |
+---------------------------------------------------------------------------------------------------------+
```

### 6.1 Stratified Group-Aware Partitioning Rules (Audit Finding R03)
Protocol v1.0.0 demanded an exact 80/20 integer split in every one of the 28 training folders. This is mathematically impossible for odd counts and small classes (e.g. Spider Mites $N = 2 \rightarrow 1.6 / 0.4$; Pepper leaf $N = 15 \rightarrow 12.0 / 3.0$).

The revised partitioning rules specify:
1. **Target Allocation:** Overall target of $\sim 1,854$ train images ($80.0\%$) and $\sim 464$ validation images ($20.0\%$) across the $2,318$ active pool.
2. **Small Class Rule (Spider Mites, $N = 2$):**  
   Both images of `Tomato two spotted spider mites leaf` ($N = 2$) are allocated to the **training partition** ($N_{\text{train}} = 2, N_{\text{val}} = 0$).
   > [!WARNING]
   > **Validation Blind Spot:** Spider Mites cannot be validated on PlantDoc validation data. In-domain validation relies entirely on PlantVillage test ($N = 252$ Spider Mites images).
3. **Deterministic Rounding for Odd Classes:** For folders with odd sample count $N_k$, train size is $\lfloor 0.8 \times N_k \rfloor$ or $\lceil 0.8 \times N_k \rceil$, balanced globally to achieve exactly $464$ validation samples.
4. **Duplicate Group Integrity:** Exact and perceptual duplicates must never be split across partitions. All duplicates remain confined to a single split.
5. **Deterministic Serialization:** Split generated with fixed random seed `42` and serialized to `ml/data/metadata/hierarchical_split_manifest.csv` before training.

---

## 7. Catastrophic Forgetting Prevention Plan

Fine-tuning on field data risks degrading the model's $99.53\%$ in-domain diagnostic competence. Seven technical safeguards are enforced:

| # | Safeguard Strategy | Operational Mechanism | Pass Condition / Failure Threshold |
| :---: | :--- | :--- | :--- |
| 1 | **Continuous In-Domain Replay** | $81.25\%$ ($26/32$) of every training batch consists of PlantVillage images. | In-domain representations receive continuous gradient reinforcement. |
| 2 | **Staged Layer Freezing** | Epochs 1–5: Freeze Conv Stem, Multi-Scale block, and Stage 1. | Protects fundamental Gabor-like edge and texture filters from gradient shock. |
| 3 | **Differential Learning Rates** | $\text{lr}_{\text{backbone}} \le 10^{-5}$, $\text{lr}_{\text{heads}} = 10^{-3}$ with Cosine Annealing. | Prevents large weight updates in convolutional feature extractors. |
| 4 | **Feature Distillation Loss** | $\mathcal{L}_{\text{distill}} = \| h_{\text{student}} - h_{\text{teacher}} \|_2^2$ applied to PlantVillage samples ($\lambda = 0.5$). | Penalizes semantic drift in the 256-dim embedding space. |
| 5 | **Dual-Domain Early Stopping** | Evaluate $\text{Val-Macro-F1}_{\text{PV}}$ and $\text{Val-Macro-F1}_{\text{PD}}$ every epoch. | **Abort training** if $\text{Val-Macro-F1}_{\text{PV}}$ drops by $> 1.0\%$ below $0.996$. |
| 6 | **Per-Class Recall Guardrails** | Log recall for all 38 classes individually on PlantVillage validation. | **Alert and evaluate** if any individual class drops by $> 5.0\%$. |
| 7 | **Strict Checkpoint Isolation** | Candidate weights saved to isolated experiment path; production checkpoint is read-only. | Zero risk of overwriting `best_model.pth`. |

---

## 8. Evaluation Design & Corrected Species Metrics

### 8.1 14-Species Taxonomy vs 13-Species PlantDoc (Audit Finding R04)
- **14-Species Model Taxonomy:** The production architecture retains all 14 species to maintain complete coverage over all 38 classes.
- **Orange Absence in PlantDoc:** Orange (*Citrus sinensis*) has **zero images** in PlantDoc train ($N = 0$) and zero in PlantDoc test ($N = 0$).
- **Macro-F1 Metric Specification:**
  On PlantDoc validation and test evaluations, **Species Macro-F1 must be computed across the 13 represented species only**:
  $$\text{Macro-F1}_{\text{species, PD}} = \frac{1}{13} \sum_{s \in \mathcal{S}_{\text{represented}}} \text{F1}_s, \quad \mathcal{S}_{\text{represented}} = \mathcal{S}_{14} \setminus \{\text{Orange}\} \tag{9}$$
  Orange ($0/0$ recall) must NOT be evaluated as $0.0$ or treated as a failure; it is excluded from the unweighted average.

### 8.2 Metric Definitions & Denominators (Audit Finding R08)
To prevent statistical distortion from rejection discarding difficult samples, every report must present:

1. **Population Exact Accuracy (Overall Accuracy):**
   $$\text{Acc}_{\text{pop}} = \frac{\sum_{i=1}^{N_{\text{total}}} \mathbf{1}(\hat{y}_i = y_i \text{ and } \text{accepted}_i)}{N_{\text{total}}} \tag{10}$$
   Rejected samples count as incorrect ($0$).
2. **Selective Accuracy (Accuracy on Accepted):**
   $$\text{Acc}_{\text{sel}} = \frac{\sum_{i \in \text{Accepted}} \mathbf{1}(\hat{y}_i = y_i)}{N_{\text{accepted}}} \tag{11}$$
3. **Coverage & Rejection Rates:**
   $$\text{Coverage} = \frac{N_{\text{accepted}}}{N_{\text{total}}}, \quad \text{Rejection Rate} = \frac{N_{\text{rejected}}}{N_{\text{total}}} = 1.0 - \text{Coverage} \tag{12}$$
4. **Conditional Disease Accuracy:**
   $$\text{Acc}_{\text{disease} \mid \text{species}} = \frac{\sum_{i \in \text{Accepted}} \mathbf{1}(\hat{y}_{\text{disease}, i} = y_{\text{disease}, i} \text{ and } \hat{s}_i = s_i^*)}{\sum_{i \in \text{Accepted}} \mathbf{1}(\hat{s}_i = s_i^*)} \tag{13}$$

---

## 9. Out-of-Distribution (OOD) Validation Design (Audit Finding R05)

### 9.1 Required 500-Image OOD Benchmark Specification
The existing 16 non-plant images are statistically inadequate. A dedicated 500-image negative benchmark is required, organized into 4 mutually exclusive categories:
1. **Man-Made Structural Artifacts ($N = 150$):** Brick buildings, concrete walls, asphalt roads, motor vehicles, interior desks, electronic screens.
2. **Organic Non-Plant Distractors ($N = 100$):** Human hands/skin, clothing fabrics, bare soil/mulch, food items, animals/insects.
3. **Unsupported Botanical Flora ($N = 150$):** Weeds, turf grass, forest trees (oak, maple, pine), houseplants (monstera, ficus) not belonging to the 14 supported species.
4. **Severe Photographic Degeneracy ($N = 100$):** Extreme motion blur, lens flare, pitch-black frames, solid white saturation, high sensor noise.

> [!CAUTION]
> **OOD Benchmark Status: NOT CURRENTLY AVAILABLE LOCALLY**  
> This 500-image dataset does **NOT exist locally**. It must be curated, checksummed, and serialized under a future authorized data acquisition directive prior to Gate E evaluation.

### 9.2 OOD Evaluation Metrics
- **$\text{FPR}_{95}$:** False positive rate on non-plant images at $95\%$ true positive rate on in-distribution plant leaves.
- **AUROC:** Area under the ROC curve using free energy score $E(x)$.
- **Target Threshold:** $\text{FPR}_{95} \le 10.0\%$.

---

## 10. Exact Model Replacement Pass/Fail Gates (Audit Finding R10)

A candidate model must pass **all six gates sequentially**. Failure at any gate triggers immediate candidate rejection.

```
+---------------------------------------------------------------------------------------------------------+
|                                     PROMOTION PASS/FAIL GATEWAY                                         |
|                                                                                                         |
|   [GATE A: Data Integrity]        ==>> Pass: Manifest hash verified, duplicate leakage = 0              |
|              |                                                                                          |
|   [GATE B: Species Recognition]   ==>> Pass: 13-Species Macro-F1 >= 0.80 on PlantDoc                    |
|              |                                                                                          |
|   [GATE C: Disease Diagnosis]     ==>> Pass: Exact field acc improves >= +10%; cross-species <= 5%      |
|              |                                                                                          |
|   [GATE D: Non-Inferiority]       ==>> Pass: PlantVillage accuracy drop <= 1.0%                         |
|              |                                                                                          |
|   [GATE E: OOD Safety]            ==>> BLOCKED (Requires 500-image OOD benchmark assembly)              |
|              |                                                                                          |
|   [GATE F: Independent Review]    ==>> Pass: Single test evaluation + human sign-off                    |
+---------------------------------------------------------------------------------------------------------+
```

### Detailed Gate Specifications:

#### Gate A — Data & Loss Integrity
- [ ] Split manifest hash verified with zero duplicate leakage across partitions.
- [ ] All 10 species-only folders + 2 ambiguous folders + Spider Mites verified with $m_{\text{disease}} = 0.0$.
- [ ] Official test splits ($8,123$ PV, $236$ PD) verified strictly untouched.

#### Gate B — Species Recognition Competence (13 Represented Species)
- [ ] Top-1 Species Accuracy on PlantDoc Validation Split $\ge 85.0\%$.
- [ ] Species Macro-F1 on PlantDoc Validation Split $\ge 0.800$ (evaluated across the **13 represented species**; Orange excluded).
- [ ] No single represented species exhibits recall $< 60.0\%$.

#### Gate C — Real-World Disease Diagnostic Improvement
- [ ] Overall exact population accuracy on PlantDoc Official Test ($N = 236$) improves by at least **$+10.0$ percentage points** over baseline (Baseline = $3.81\% \rightarrow$ Target $\ge 13.81\%$).
- [ ] PlantDoc Official Test Macro-F1 improves over baseline ($0.1322 \rightarrow$ Target $\ge 0.2500$).
- [ ] Cross-species false diagnoses decrease from $41.2\%$ to $\le 5.0\%$ of errors.

#### Gate D — In-Domain Non-Inferiority (Catastrophic Forgetting Check)
- [ ] PlantVillage Held-Out Test Accuracy ($N = 8,123$) remains **$\ge 98.53\%$** (maximum allowable degradation $\le 1.0\%$ from $99.53\%$).
- [ ] PlantVillage Macro-F1 remains $\ge 0.9850$ (baseline $0.9976$).
- [ ] No individual production class suffers a recall drop $> 5.0\%$ compared to baseline.

#### Gate E — Out-of-Distribution Safety Gate (**CURRENTLY BLOCKED**)
- [ ] **PREREQUISITE BLOCKER:** 500-image OOD benchmark must be curated and checksummed.
- [ ] Non-plant false acceptance rate on 500-image OOD benchmark $\le 10.0\%$ at $95\%$ true leaf retention ($\text{FPR}_{95} \le 10.0\%$).
- [ ] Zero synthetic non-plant images accepted with confidence $\ge 80\%$.

#### Gate F — Final Independent Verification & Promotion
- [ ] Evaluation executed exactly once under frozen protocol scripts.
- [ ] Full prediction log CSV and confusion matrices committed to audit archive.
- [ ] Candidate checkpoint SHA-256 recorded and verified.
- [ ] Explicit human review and written authorization granted before any file replacement.

---

## 11. Required Failure Analysis Protocol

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

*Mandatory Safety Policy:* Under no circumstances may the application invent a fallback plant disease (e.g. Tomato Early Blight) when model confidence is low or input characteristics conflict with the host crop taxonomy.

---

## 12. Remaining Unresolved Questions

1. **OOD Benchmark Ingestion Directive:** An authorized directive is required to ingest or curate the 500 non-plant OOD benchmark images locally.
2. **Empirical Sensitivity of Prior Weight ($\gamma$):** Hyperparameter $\gamma \in [0.5, 2.0]$ should be swept on the PlantDoc validation partition ($N = 464$) during Phase A.
3. **Multi-Species Overlap:** Evaluation of model response when two distinct crop leaves overlap in a single frame.

---

## 13. Final Governance Assessment

In strict accordance with directive `FG-HIERARCHICAL-PROTOCOL-REVISION-001`, this protocol is finalized as:

# **REVISED PROTOCOL V1.1 APPROVED FOR GOVERNANCE REVIEW**

### Summary of Revision Status:
- **Protocol Version:** `1.1.0-REVISED`
- **Execution Status:** **STRICTLY NOT AUTHORIZED.** This document represents a technical specification only.
- **Model Checkpoint:** Production checkpoint `best_model.pth` is untouched (SHA-256: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`).
- **Audit Findings:** All 10 mandatory audit corrections (R01–R10) from `FG-HIERARCHICAL-PROTOCOL-AUDIT-001` are fully reconciled.
- **Gate E Status:** Formally documented as **BLOCKED** pending curation of the 500-image OOD benchmark.
