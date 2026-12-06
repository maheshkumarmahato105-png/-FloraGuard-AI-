# FG-HIERARCHICAL-PROTOCOL-AUDIT-001: Independent Mathematical, Dataset and Governance Verification

**Audit Directive:** `FG-HIERARCHICAL-PROTOCOL-AUDIT-001`  
**Audit Classification:** Independent Read-Only Technical Audit  
**Audit Target:** `experiments/FG-HIERARCHICAL-TRAINING-PROTOCOL-001/FG_HIERARCHICAL_TRAINING_PROTOCOL.md`  
**Target Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` (SHA-256: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`)  
**Training Authorization:** **NOT GRANTED**  
**Production Modification:** **STRICTLY PROHIBITED**  
**Audit Date:** 2026-11-25  
**Deliverable Path:** `experiments/FG-HIERARCHICAL-PROTOCOL-AUDIT-001/FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md`  

---

## 1. Executive Summary & Audit Classification

This audit conducted an independent, evidence-based verification of the proposed training protocol `FG-HIERARCHICAL-TRAINING-PROTOCOL-001`. The audit evaluated all mathematical formulas, dataset reconciliations, sampling derivations, architectural specifications, loss-masking rules, and promotion criteria.

```
+---------------------------------------------------------------------------------------------------------+
|                                    INDEPENDENT AUDIT VERDICT SCORECARD                                  |
+---+------------------------------------------+-----------------------+----------------------------------+
| # | Dimension Audited                        | Audit Finding Status  | Primary Observation / Defect     |
+---+------------------------------------------+-----------------------+----------------------------------+
| A | Dataset Arithmetic Reconciliation        | VERIFIED_ERROR        | Spider Mites double-counted (2320)|
| B | Taxonomy and 38-Class Mapping            | VERIFIED_RISK         | Orange absent in field data      |
| C | Sample-Level Loss Masking Policy         | NO_ISSUE_FOUND        | Species-only masking confirmed   |
| D | Sampling Mathematics & Multipliers       | VERIFIED_ERROR        | 3.25x actual vs ~4x claimed      |
| E | Architecture & Species-Prior Formula     | UNJUSTIFIED_ASSUMPTION| -4.6 logit penalty is conditional|
| F | Split Integrity & Small-Class Feasibility| VERIFIED_RISK         | Spider Mites N=2 unvalidatable   |
| G | Catastrophic Forgetting Safeguards       | NO_ISSUE_FOUND        | Replay + distillation sound      |
| H | Promotion Gates A–F Specification        | INSUFFICIENT_EVIDENCE | 500-image OOD benchmark missing  |
| I | Metric Definitions & Denominator Rules   | NO_ISSUE_FOUND        | Population accuracy enforced     |
+---+------------------------------------------+-----------------------+----------------------------------+
| FINAL GOVERNANCE DECISION: B. AUDIT CONDITIONAL — CORRECTIONS REQUIRED BEFORE APPROVAL                  |
+---------------------------------------------------------------------------------------------------------+
```

### Core Audit Findings:
1. **Arithmetic Discrepancy Resolved ($2,318$ vs $2,320$):**  
   The target protocol contains an internal arithmetic inconsistency: listing 16 explicit disease folders ($1,306$), 10 species-only folders ($756$), 2 ambiguous folders ($256$), and Spider Mites ($2$) sums to **$2,320$**, not $2,318$. The audit proved that `Tomato two spotted spider mites leaf` ($N = 2$) is **already included** as the 16th explicit disease folder ($1,304 + 2 = 1,306$). Listing it separately constitutes a double count. The true reconciled active training count is strictly **$2,318$ images**.
2. **Sampling Boost Overstatement ($3.25\times$ vs $4.0\times$):**  
   The protocol asserted that an 80/20 batch (26 PV / 6 PD) provides a "$\sim 4\times$ relative sampling boost over pure random concatenation". Independent recalculation proves the natural PlantDoc proportion is $5.7716\%$, and the batch proportion is $18.75\%$. The actual oversampling factor is **$3.2487\times \approx 3.25\times$** (an overstatement of $+23.1\%$).
3. **Logit Penalty Formula Assumptions ($-4.6$ vs Variable Range):**  
   The claim that non-host diseases receive a $-4.6$ logit penalty holds only under the narrow condition that the residual $0.01$ probability is concentrated entirely on a single competing species ($\ln(0.01) \approx -4.605$). If residual probability is distributed across multiple species, or hits the numerical floor $\epsilon = 10^{-7}$, the penalty varies from **$-7.2$ to $-16.1$ logits**.
4. **Gate E Prerequisite Missing (500-Image OOD Set Missing):**  
   Promotion Gate E mandates measuring $\text{FPR}_{95} \le 10.0\%$ on a 500-image negative benchmark. Physical disk inspection confirms that **only 16 non-plant images exist locally**. Gate E is currently untestable until this dataset is curated.
5. **Final Governance Verdict:**  
   **AUDIT CONDITIONAL — CORRECTIONS REQUIRED BEFORE APPROVAL.** The core multi-task architecture and loss-masking logic are scientifically sound, but seven specific numerical and procedural corrections must be resolved before human review can authorize execution.

---

## 2. Audit Scope, Boundaries, and Files Examined

### 2.1 Audit Boundaries
This audit was executed under strictly read-only authorization. No training commands, optimizer initializations, weight modifications, or source code edits were performed. The production checkpoint [best_model.pth](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth) was verified via SHA-256 (`fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`) and remains unmodified.

### 2.2 Files Examined
- **Target Protocol:** [experiments/FG-HIERARCHICAL-TRAINING-PROTOCOL-001/FG_HIERARCHICAL_TRAINING_PROTOCOL.md](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-HIERARCHICAL-TRAINING-PROTOCOL-001/FG_HIERARCHICAL_TRAINING_PROTOCOL.md)
- **Manifest:** [ml/data/metadata/split_manifest.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/data/metadata/split_manifest.csv) ($56,954$ rows)
- **Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
- **Architecture Code:** `ml/src/models/agrivision_cnn.py`, `residual_block.py`
- **Prior Audit Reports:** `FG-FIELD-ROOT-CAUSE-002`, `FG-TRAINING-READINESS-003`, `RESULTS_INTEGRITY_AUDIT.md`, `Exp-7`, `Exp-8`, `Exp-9`, `Exp-10`
- **OOD Log:** `ml/experiments/evaluation/reports/real_validation_non_plant_sample.csv` ($N = 16$)

---

## 3. Audit A — Dataset Arithmetic and Reconciliation

### 3.1 The $2,318$ vs $2,320$ PlantDoc Discrepancy Resolved
In Section 2 and Section 4.2 of `FG-HIERARCHICAL-TRAINING-PROTOCOL-001`, the text breaks down PlantDoc into:
- 16 Explicit Disease folders: $1,306$ active images
- 10 Species-Only folders: $756$ active images
- Ambiguous Corn leaf blight: $178$ active images
- Ambiguous Apple rust leaf: $78$ active images
- Spider Mites: $2$ active images

Summing these reported numbers:
$$1,306 + 756 + 178 + 78 + 2 = \mathbf{2,320\text{ images}}$$
Yet the reported total active training images is **$2,318$ images**.

#### Proof of Double-Counting:
A folder-by-folder audit of [ml/data/metadata/split_manifest.csv](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/data/metadata/split_manifest.csv) proves:
- The 15 non-spider-mite explicit disease folders contain exactly **$1,304$ active images**.
- The `Tomato two spotted spider mites leaf` folder contains exactly **$2$ active images**.
- Together, the 16 explicit disease folders contain $1,304 + 2 = \mathbf{1,306\text{ active images}}$.
- Therefore, listing "Explicit disease folders: 1,306" and then adding "Spider mites: 2" separately counts the 2 spider mite images twice.
- The correct arithmetic decomposition is:
  $$\mathbf{1,306}\text{ (16 Explicit Disease Folders)} + \mathbf{756}\text{ (10 Species-Only Folders)} + \mathbf{256}\text{ (2 Ambiguous Folders)} = \mathbf{2,318\text{ Active Images}}$$

### 3.2 Master PlantDoc Training Reconciliation Table

| Category Group | Folder Name | Disk Files | Active Manifest | Excluded Duplicates | Quarantined Corrupt | Species Eligible? | Disease Eligible? | Evidence Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Explicit Disease** | `Apple Scab Leaf` | 83 | 83 | 0 | 0 | Yes | Yes | Pathologist ground truth |
| **Explicit Disease** | `Bell_pepper leaf spot` | 62 | 62 | 0 | 0 | Yes | Yes | Bacterial spot match |
| **Explicit Disease** | `Corn Gray leaf spot` | 64 | 62 | 2 | 0 | Yes | Yes | Fungal pathology match |
| **Explicit Disease** | `Corn rust leaf` | 106 | 106 | 0 | 0 | Yes | Yes | Rust pathology match |
| **Explicit Disease** | `Potato leaf early blight` | 108 | 105 | 3 | 0 | Yes | Yes | *Alternaria solani* match |
| **Explicit Disease** | `Potato leaf late blight` | 97 | 94 | 2 | 1 | Yes | Yes | *Phytophthora* match |
| **Explicit Disease** | `Squash Powdery mildew leaf` | 124 | 124 | 0 | 0 | Yes | Yes | Mildew pathology match |
| **Explicit Disease** | `Tomato Early blight leaf` | 79 | 77 | 2 | 0 | Yes | Yes | *Alternaria solani* match |
| **Explicit Disease** | `Tomato Septoria leaf spot` | 140 | 137 | 3 | 0 | Yes | Yes | Septoria pathology match |
| **Explicit Disease** | `Tomato leaf bacterial spot` | 101 | 101 | 0 | 0 | Yes | Yes | Xanthomonas match |
| **Explicit Disease** | `Tomato leaf late blight` | 101 | 100 | 1 | 0 | Yes | Yes | *Phytophthora* match |
| **Explicit Disease** | `Tomato leaf mosaic virus` | 44 | 44 | 0 | 0 | Yes | Yes | Viral pathology match |
| **Explicit Disease** | `Tomato leaf yellow virus` | 70 | 69 | 1 | 0 | Yes | Yes | TYLCV match |
| **Explicit Disease** | `Tomato mold leaf` | 85 | 84 | 1 | 0 | Yes | Yes | Leaf mold match |
| **Explicit Disease** | `Tomato two spotted spider mites`| 2 | 2 | 0 | 0 | Yes | **Masked (N=2)** | Degenerate small sample |
| **Explicit Disease** | `grape leaf black rot` | 56 | 56 | 0 | 0 | Yes | Yes | Black rot match |
| *Subtotal Explicit* | *16 Folders (incl. Spider Mites)*| *1,322* | *1,306* | *15* | *1* | *All Yes* | *15 Yes, 1 Masked*| *Manifest audit* |
| **Species-Only** | `Apple leaf` | 82 | 82 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Bell_pepper leaf` | 53 | 53 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Blueberry leaf` | 104 | 103 | 1 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Cherry leaf` | 47 | 47 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Peach leaf` | 102 | 102 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Raspberry leaf` | 112 | 112 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Soyabean leaf` | 57 | 57 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Strawberry leaf` | 88 | 88 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `Tomato leaf` | 55 | 55 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| **Species-Only** | `grape leaf` | 57 | 57 | 0 | 0 | Yes | **Masked (0.0)** | Species known; health unknown |
| *Subtotal Species-Only*| *10 Folders* | *757* | *756* | *1* | *0* | *All Yes* | *All Masked (0.0)*| *Manifest audit* |
| **Ambiguous** | `Corn leaf blight` | 179 | 178 | 1 | 0 | Yes | **Masked (0.0)** | Broad blight complex |
| **Ambiguous** | `Apple rust leaf` | 78 | 78 | 0 | 0 | Yes | **Masked (0.0)** | Multi-species rust |
| *Subtotal Ambiguous* | *2 Folders* | *257* | *256* | *1* | *0* | *All Yes* | *All Masked (0.0)*| *Manifest audit* |
| **TOTAL ACTIVE TRAIN** | **28 Folders** | **2,336** | **2,318** | **17** | **1** | **2,318** | **1,304** | **Reconciled exactly** |

### 3.3 PlantVillage and Official Test Counts Verification
- **PlantVillage Train Split:** Exactly **$37,844$ active images** across 38 classes (Verified in manifest).
- **PlantVillage Validation Split:** Exactly **$8,127$ active images** (Verified in manifest).
- **PlantVillage Official Test Split:** Exactly **$8,123$ active images** (Verified in manifest).
- **PlantVillage Excluded Duplicates:** Exactly **$287$ images** ($37,844 + 8,127 + 8,123 + 287 = \mathbf{54,381\text{ files on disk}}$).
- **PlantDoc Official Test Split:** Exactly **$236$ active images** across 27 folders (Verified on disk and in manifest).

---

## 4. Audit B — Taxonomy and Class Mapping

### 4.1 Master 38-Class Taxonomy Audit
The audit verified that every one of the 38 production classes belongs to exactly one host crop species:

```
+---------------------------------------------------------------------------------------------------------+
|                                    14-SPECIES TAXONOMIC ASSIGNMENT                                      |
+---+-------------------+--------------------+------------------------+-----------------------------------+
| # | Host Crop Species | Botanical Name     | Production Class Count | Associated Canonical Classes      |
+---+-------------------+--------------------+------------------------+-----------------------------------+
| 1 | Apple             | Malus domestica    | 4 Classes              | scab, black_rot, rust, healthy    |
| 2 | Blueberry         | Vaccinium corymb.  | 1 Class                | healthy                           |
| 3 | Cherry            | Prunus avium/cer.  | 2 Classes              | healthy, powdery_mildew           |
| 4 | Corn (Maize)      | Zea mays           | 4 Classes              | gray_spot, rust, blight, healthy  |
| 5 | Grape             | Vitis vinifera     | 4 Classes              | black_rot, esca, blight, healthy  |
| 6 | Orange (Citrus)   | Citrus sinensis    | 1 Class                | huanglongbing (citrus greening)   |
| 7 | Peach             | Prunus persica     | 2 Classes              | bacterial_spot, healthy           |
| 8 | Bell Pepper       | Capsicum annuum    | 2 Classes              | bacterial_spot, healthy           |
| 9 | Potato            | Solanum tuberosum  | 3 Classes              | early_blight, late_blight, healthy|
| 10| Raspberry         | Rubus idaeus       | 1 Class                | healthy                           |
| 11| Soybean           | Glycine max        | 1 Class                | healthy                           |
| 12| Squash            | Cucurbita pepo     | 1 Class                | powdery_mildew                    |
| 13| Strawberry        | Fragaria x ananassa| 2 Classes              | healthy, leaf_scorch              |
| 14| Tomato            | Solanum lycopers.  | 10 Classes             | 8 diseases, 1 mite, 1 healthy     |
+---+-------------------+--------------------+------------------------+-----------------------------------+
| TOTAL: 14 SPECIES     | —                  | 38 CLASSES             | Exactly 1 host per disease        |
+---------------------------------------------------------------------------------------------------------+
```

### 4.2 Mapping Status Classification Breakdown
- **`EXACT_MATCH` (16 classes):** Direct biological and pathogen correspondence between PlantVillage and PlantDoc. Fully supported for disease training.
- **`SPECIES_ONLY` (10 classes):** Host species is verified; health status is unverified. **Must be masked out of disease training.**
- **`AMBIGUOUS` (1 class, `corn__northern_leaf_blight`):** PlantDoc folder `Corn leaf blight` covers multiple blight species (*Exserohilum turcicum*, *Bipolaris maydis*, *Colletotrichum*). Safe for species supervision; masked from disease head.
- **`TAXONOMIC_MISMATCH` (1 class, `apple__cedar_apple_rust`):** PlantDoc folder `Apple rust leaf` covers *Gymnosporangium* genus rather than strictly Cedar Apple Rust. Safe for species; masked from disease head.
- **`ABSENT_FROM_PLANTDOC` (10 classes):** Zero ground-truth field images exist (`apple__black_rot`, `cherry__powdery_mildew`, `corn__healthy`, `grape__esca_black_measles`, `grape__leaf_blight_isariopsis`, `orange__huanglongbing_citrus_greening`, `peach__bacterial_spot`, `potato__healthy`, `strawberry__leaf_scorch`, `tomato__target_spot`). Must be trained exclusively with PlantVillage data and guarded by OOD rejection.

---

## 5. Audit C — Sample-Level Loss Masking Policy

### 5.1 Verification of the Species-Only Masking Rule
The target protocol's mandatory rule:
$$\text{DISEASE\_LOSS\_WEIGHT} = 0.0 \quad \text{for all 10 species-only folders}$$
is **fully validated and scientifically essential**.

#### Supporting Evidence from Sample Audit:
Our independent audit of 100 sampled images from the 10 species-only folders in `FG-TRAINING-READINESS-003` confirmed that **$48\%$ of sampled leaves exhibited visible necrosis, chlorosis, or spots**. Permitting these images to supervise disease classification would induce catastrophic label poisoning. Masking their disease loss while retaining their species loss ($m_{\text{species}} = 1.0$) safely extracts $756$ field images of host foliage morphology without corrupting pathology weights.

### 5.2 Distillation Target Safety
The protocol restricts knowledge distillation exclusively to PlantVillage training samples ($m_{\text{distill}} = 1.0$ for PV, $0.0$ for PD). This is **verified sound**: because the teacher model is uncalibrated on field images (mean error confidence $81.95\%$), distilling teacher logits on PlantDoc images would transfer distorted representations to the student.

---

## 6. Audit D — Sampling Mathematics

### 6.1 Recalculation of Proposed 80/20 Batching
The protocol proposes a batch of $B = 32$ images comprising **$26$ PlantVillage images** and **$6$ PlantDoc images**.

```
+---------------------------------------------------------------------------------------------------------+
|                                    SAMPLING MATHEMATICS RECALCULATION                                   |
+---------------------------------------------------------------------------------------------------------+
| 1. Domain Proportions in Training Set:                                                                  |
|    - PlantVillage: 37,844 images = 94.2284%                                                             |
|    - PlantDoc:      2,318 images =  5.7716%                                                             |
|                                                                                                         |
| 2. Batch Proportions (26 PV / 6 PD):                                                                    |
|    - PlantVillage Batch %: 26 / 32 = 81.2500%                                                           |
|    - PlantDoc Batch %:      6 / 32 = 18.7500%                                                           |
|                                                                                                         |
| 3. Oversampling Factor:                                                                                 |
|    - Actual PlantDoc Oversampling = 18.7500% / 5.7716% = 3.2487x  (approx 3.25x)                        |
|    - Protocol Claim: "This gives PlantDoc field images a ~4x relative sampling boost"                   |
|    - AUDIT FINDING: 3.25x != 4.0x (Mathematical overstatement of +23.1% in protocol text)               |
|                                                                                                         |
| 4. Theoretical Square-Root Temperature Sampling (alpha = 0.5):                                          |
|    - sqrt(37844) = 194.535, sqrt(2318) = 48.146                                                         |
|    - Theoretical P(PD) = 48.146 / (194.535 + 48.146) = 19.839% (approx 19.84%)                         |
|    - Continuous batch expectation: 0.19839 * 32 = 6.348 images                                          |
|    - Discretized batch selection: 6 images (18.75%)                                                     |
+---------------------------------------------------------------------------------------------------------+
```

### 6.2 Epoch Exposure Derivations
- **Definition of 1 Epoch:** 1 complete pass over the primary PlantVillage training corpus ($37,844$ images).
- **Optimizer Steps per Epoch:**
  $$\text{Steps} = \frac{37,844}{26} = 1,455.54 \approx \mathbf{1,456\text{ steps}}$$
- **PlantDoc Images Drawn per Epoch:**
  $$\text{Samples Drawn} = 1,455.54 \times 6 = \mathbf{8,733.2\text{ samples}}$$
- **Mean Exposures per PlantDoc Image per Epoch:**
  $$\text{Exposures} = \frac{8,733.2}{2,318} = \mathbf{3.7676\times \approx 3.77\times}$$
  *(Matches the protocol's claim of "$\sim 3\text{--}4\times$ per epoch").*
- **50/50 Sampling Comparison:**
  If batches were split $16 / 16$, steps $= 37,844 / 16 = 2,365.25$. PlantDoc draws $= 37,844$. Exposures $= 37,844 / 2,318 = \mathbf{16.326\times \approx 16.3\times}$.
  *(Verified: The protocol's claim of $16.3\times$ repetition under 50/50 sampling is mathematically exact).*

---

## 7. Audit E — Architecture and Species-Prior Formula

### 7.1 Mathematical Audit of the Soft-Masking Formula
The protocol defines the conditioned disease logit as:
$$\tilde{z}_c = z_{\text{disease}, c} + \gamma \cdot \log\left( \max\left( \sum_{s=1}^{14} P(s \mid x) \cdot M_{s, c}, \; \epsilon \right) \right)$$

#### Key Algebraic Simplification:
Since every disease class $c$ belongs to **exactly one host species $s_c$**, the incidence matrix column has exactly one non-zero entry ($M_{s_c, c} = 1$, and $M_{s, c} = 0$ for $s \neq s_c$). Thus, the summation collapses identically to:
$$\sum_{s=1}^{14} P(s \mid x) \cdot M_{s, c} = P(s_c \mid x)$$
The formula simplifies directly to:
$$\tilde{z}_c = z_{\text{disease}, c} + \gamma \cdot \log\left( \max\left( P(s_c \mid x), \; \epsilon \right) \right)$$

#### Audit of the Claimed "$-4.6$ Logit Penalty":
The protocol asserts: *"When species confidence is high ($P(\text{Potato}) = 0.99$), non-potato diseases receive a $-4.6$ logit penalty"*.
- **Mathematical Reality:**
  $\ln(0.01) = -4.60517 \approx -4.6$.
  This penalty of $-4.6$ occurs **if and only if** the competing species has probability mass exactly equal to $0.01$ (i.e., $1\%$).
  In reality:
  - If the remaining $0.01$ probability is distributed equally across the other 13 species, each receives $P(s) = 0.01 / 13 \approx 0.000769$. Then the penalty is $\ln(0.000769) = \mathbf{-7.17\text{ logits}}$.
  - If a species receives near-zero probability ($P(s) \le 10^{-7}$), it hits the clamp $\epsilon = 10^{-7}$, receiving a penalty of $\ln(10^{-7}) = \mathbf{-16.12\text{ logits}}$.
  - **Audit Finding:** The $-4.6$ figure is not a general penalty; it is the *minimum* penalty under an extreme two-species split. The actual penalty ranges from **$-4.6$ to $-16.1$ logits**.

### 7.2 Failure Mode Analysis of the Soft-Masking Prior
1. **Confident Species Error Cascading:** If Stage 3 confidently misclassifies species (e.g., $P(\text{Tomato}) = 0.99$ on a real Potato leaf), the true Potato disease logit is penalized by $-16.1$ logits. Soft-masking does **not** protect against confident Stage 3 errors. It only prevents cascading when species confidence is divided.
2. **Stage 1 Botanical Verifier Heuristic Blind Spot:** Stage 1 uses HSV green coverage ($> 15\%$) + Laplacian variance ($> 20.0$) + classifier energy. This is a heuristic pre-filter, **not a validated detector**. Green plastic, green cloth, and painted walls have $>15\%$ green coverage; and uncalibrated CNNs output low energy on buildings (as proven by our audit showing a brick building achieved confidence $0.999997$ and negative energy $-8.20$).

---

## 8. Audit F — Data Split and Validation Integrity

### 8.1 Active PlantDoc Train Split Partitioning ($N = 2,318$)
The protocol proposes an $80/20$ stratified train/validation split:
- **Proposed Train Split ($80\%$):** $1,854$ images
- **Proposed Validation Split ($20\%$):** $464$ images

#### Mathematical Verification of Stratification Across 28 Folders:
Applying exact $20\%$ rounding per folder:
- Sum of validation allocations $= \mathbf{462\text{ images}}$ ($19.93\%$)
- Sum of training allocations $= \mathbf{1,856\text{ images}}$ ($80.07\%$)
- Total $= 462 + 1,856 = \mathbf{2,318\text{ images}}$ (Exact match).

### 8.2 Critical Small-Sample Validation Blind Spots
The audit identified severe validation feasibility risks for minor classes:
- **`Tomato two spotted spider mites leaf` ($N = 2$ total in train):**  
  Rounding $2 \times 0.20 = 0.4 \rightarrow \mathbf{0\text{ validation images}}$. Spider mites **cannot be validated** on PlantDoc validation data! If forced to 1 train and 1 val, validation metric is an uninformative binary flip ($0\%$ or $100\%$).
- **`Tomato leaf mosaic virus` ($N = 44$):** Validation split has only $9$ images.
- **`Cherry leaf` ($N = 47$):** Validation split has only $9$ images.
- **Audit Requirement:** The protocol must explicitly state that minor classes with $N_{\text{val}} < 10$ have wide confidence intervals ($\pm 15\text{--}20\%$) and cannot serve as decisive early-stopping triggers.

---

## 9. Audit G — Catastrophic Forgetting Safeguards

The protocol's seven catastrophic forgetting safeguards were independently evaluated:

| Safeguard | Architectural Validity | Feasibility Assessment | Audit Evaluation |
| :--- | :---: | :---: | :--- |
| **Mixed-Domain Replay** | High | Feasible | $80.2\%$ PV batches guarantee continuous gradient reinforcement for laboratory features. |
| **Staged Layer Freezing** | High | Feasible | Freezing stem and early stages for 5 epochs prevents initial gradient shock. |
| **Differential Learning Rates** | High | Feasible | $\text{lr}_{\text{backbone}} = 10^{-5}$ vs $\text{lr}_{\text{head}} = 10^{-3}$ protects convolutional features. |
| **Feature Distillation Loss** | High | Feasible | $L_2$ embedding penalty ($\lambda = 0.5$) strictly on PV samples preserves 256-dim space. |
| **Dual Early Stopping** | High | Feasible | Aborting if $\text{Macro-F1}_{\text{PV}}$ drops $> 1.0\%$ below $0.996$ protects in-domain competence. |
| **Per-Class Recall Guardrails**| High | Feasible | Monitoring individual 38-class recall prevents silent degradation of minor classes. |
| **Preserved Checkpoint** | High | Feasible | Production checkpoint remains read-only; candidate weights saved to isolated path. |

---

## 10. Audit H — Promotion Gates A through F

### Evaluation of Gate Criteria:

```
+---------------------------------------------------------------------------------------------------------+
|                                      PROMOTION GATES AUDIT MATRIX                                       |
+---+----------------------------+-----------------------+------------------------------------------------+
| # | Gate Name                  | Target Protocol Spec  | Audit Evaluation & Missing Prerequisites       |
+---+----------------------------+-----------------------+------------------------------------------------+
| A | Data Integrity Gate        | Zero leakage, masks ok| PASS: Clear, reproducible, manifest-verifiable |
| B | Species Recognition Gate   | Acc >= 85%, F1 >= 0.80| CONDITIONAL: Orange absent from PD (0/0 recall)|
| C | Disease Diagnosis Gate     | Field acc >= 13.81%   | PASS: Population denominator strictly enforced |
| D | In-Domain Non-Inferiority  | PV Acc >= 98.53%      | PASS: 1% drop margin is rigorous & safe        |
| E | OOD Safety Gate            | FPR95 <= 10.0% (N=500)| BLOCKED: 500-image OOD benchmark missing on disk|
| F | Independent Final Promotion| Human written approval| PASS: Prevents automated production overwrite  |
+---+----------------------------+-----------------------+------------------------------------------------+
```

#### Detailed Gate Deficiencies:
1. **Gate B (Species Macro-F1 Ambiguity):** Orange (*Citrus sinensis*) has $0$ images in PlantDoc train and test. In a 14-species confusion matrix on PlantDoc validation, Orange has $0$ true instances, making recall undefined ($0/0$). If counted as $0.0$, maximum possible macro-F1 is capped at $13/14 = 0.928$. Gate B must specify whether Species Macro-F1 is evaluated across the **13 represented species** on PlantDoc.
2. **Gate E (Missing Local Dataset):** Gate E mandates evaluation on a 500-image negative benchmark. Only 16 non-plant images exist locally in `real_validation_non_plant_sample.csv`. **Gate E cannot be satisfied without first curating this dataset.**

---

## 11. Audit I — Metric Definitions and Statistical Validity

### 11.1 Population Accuracy vs. Selective Accuracy
The protocol strictly requires reporting:
- **Overall Exact Population Accuracy:**
  $$\text{Acc}_{\text{pop}} = \frac{\sum_{i=1}^N \mathbf{1}(\hat{y}_i = y_i \text{ and } \text{accepted}_i)}{N}$$
  *(Rejected images strictly count as incorrect in the denominator $N$).*
- **Selective Accuracy on Accepted:**
  $$\text{Acc}_{\text{selective}} = \frac{\sum_{i=1}^N \mathbf{1}(\hat{y}_i = y_i \text{ and } \text{accepted}_i)}{\sum_{i=1}^N \mathbf{1}(\text{accepted}_i)}$$
- **Coverage:**
  $$\text{Coverage} = \frac{\sum_{i=1}^N \mathbf{1}(\text{accepted}_i)}{N}$$
- **Audit Verdict:** Verified sound. This dual reporting completely prevents a model from artificially boosting its reported accuracy by rejecting all difficult cases.

---

## 12. Audit J — Prioritized Correction Register

Every finding identified during this audit is formally cataloged below with severity, evidence, and required remediation:

| ID | Finding Description | Severity | Classification | Concrete Evidence | Required Protocol Correction | Training Blocker? |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| **J-01** | **PlantDoc Inventory Double-Count** | **MEDIUM** | `VERIFIED_ERROR` | $1,306 + 756 + 178 + 78 + 2 = 2,320 \neq 2,318$. Spider Mites ($N=2$) was counted twice. | Clarify that the 16 explicit disease folders ($N=1,306$) already include Spider Mites ($N=2$). Total active is $1,306 + 756 + 256 = 2,318$. | **No** (Arithmetic fix) |
| **J-02** | **500-Image OOD Benchmark Missing** | **CRITICAL** | `INSUFFICIENT_EVIDENCE` | Gate E requires 500-image OOD evaluation; only 16 non-plant images exist locally. | Curate, checksum, and manifest a 500-image negative OOD benchmark locally before Gate E sign-off. | **YES (for Gate E)** |
| **J-03** | **Oversampling Factor Overstated** | **MEDIUM** | `VERIFIED_ERROR` | Protocol claimed $\sim 4\times$ boost. Actual: $18.75\% / 5.7716\% = 3.25\times$ ($-18.8\%$ error). | Update text to state $3.25\times$ oversampling factor, or increase batch allocation to 7–8 images for $4\times$. | **No** (Text correction) |
| **J-04** | **Logit Penalty Assumption Imprecision** | **MEDIUM** | `UNJUSTIFIED_ASSUMPTION` | Claimed $-4.6$ penalty assumes residual $0.01$ mass on one class. Reality ranges $-4.6$ to $-16.1$. | Update text to state penalty ranges from $-4.6$ to $-16.1$ depending on probability distribution and $\epsilon$. | **No** (Text correction) |
| **J-05** | **Orange Absence in Gate B Species Macro-F1**| **HIGH** | `VERIFIED_RISK` | Orange has 0 field samples in PlantDoc; recall is $0/0$, distorting 14-species macro-F1. | Explicitly define Gate B Species Macro-F1 as evaluated across the 13 represented species on PlantDoc. | **YES (for Gate B)** |
| **J-06** | **Spider Mites Validation Degeneracy** | **MEDIUM** | `VERIFIED_RISK` | $N=2$ in PlantDoc train leaves 0 validation samples under stratified 80/20 split. | Explicitly document that Spider Mites cannot be validated on PlantDoc validation data. | **No** (Limitation noted) |
| **J-07** | **Stage 1 Botanical Verifier Heuristic Blind Spot** | **HIGH** | `VERIFIED_RISK` | Green coverage + edge density + classifier energy cannot reliably reject green non-plants or buildings. | Reclassify Stage 1 as an unvalidated heuristic pre-filter; mandate dedicated botanical verifier in future. | **No** (Governance caution) |

---

## 13. Unresolved Questions

1. **Negative OOD Benchmark Source:** Where will the 500 non-plant images for Gate E be acquired without external downloads during restricted modes? (Must be acquired under a future authorized data ingestion directive).
2. **Optimal Soft-Masking Prior Weight ($\gamma$):** What is the empirical sensitivity of $\gamma \in [0.5, 2.0]$ on the PlantDoc validation partition?
3. **Multi-Species Occlusion Handling:** If an outdoor image contains a tomato leaf overlapping a weed or bean plant, does the species head produce an uncalibrated mixed embedding?

---

## 14. Final Governance Decision

In accordance with Section 14 of the audit directive, exactly one status is assigned:

# **B. AUDIT CONDITIONAL — CORRECTIONS REQUIRED BEFORE APPROVAL**

### Summary of Audit Determination:
The target protocol `FG-HIERARCHICAL-TRAINING-PROTOCOL-001` provides a **solid, well-conceived architectural foundation** (multi-task backbone, soft species-prior masking, and sample-level disease loss zeroing for species-only folders). However, **it cannot be approved for execution in its current state** due to:
1. The arithmetic discrepancy in the training inventory (Finding J-01).
2. The overstatement of the domain oversampling multiplier ($3.25\times$ vs $4.0\times$, Finding J-03).
3. The complete absence of the 500-image negative benchmark required for Gate E (Finding J-02).
4. The unhandled 0-instance Orange species in the Gate B macro-F1 specification (Finding J-05).

Once these corrections are integrated into the protocol and the OOD benchmark is assembled under an authorized directive, the protocol will be eligible for promotion to **TRAINING AUTHORIZED**.

---

### Strict Execution Status
- **Training Authorization:** **NOT GRANTED.**
- **Fine-Tuning:** **NOT AUTHORIZED.**
- **Production Checkpoint SHA-256:** `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` (**Verified Intact**).
- **Target Protocol:** Unchanged.
- **Production Files Modified:** **0**.
- **Deliverable:** [experiments/FG-HIERARCHICAL-PROTOCOL-AUDIT-001/FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-HIERARCHICAL-PROTOCOL-AUDIT-001/FG_HIERARCHICAL_PROTOCOL_AUDIT_REPORT.md).

*Audit completed. Standing by for human review.*
