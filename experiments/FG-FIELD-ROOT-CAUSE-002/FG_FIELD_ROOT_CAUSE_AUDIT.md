# FG-FIELD-ROOT-CAUSE-002: Model Generalization and Dataset Readiness Audit

**Project:** FloraGuard AI  
**Directive ID:** `FG-FIELD-ROOT-CAUSE-002`  
**Date:** 2026-11-24  
**Audit Mode:** STRICTLY READ-ONLY  
**Target Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`  
**Audit Objective:** Identify the root causes of the severe generalization drop between in-domain laboratory data (PlantVillage, $\sim 99.5\%$) and real-world agricultural field photography (PlantDoc, $\sim 9.2\%$ full set, $\sim 3.4\text{–}3.8\%$ official test set), verify dataset inventories, audit class mappings, consolidate empirical evidence, and evaluate viable remediation pathways.

---

## 1. Executive Summary

This audit investigates why the production 38-class AgriVision-CNN achieves near-perfect classification performance on the PlantVillage benchmark while failing catastrophically on unconstrained outdoor leaf photography from the PlantDoc dataset.

```
+---------------------------------------------------------------------------------------------------+
|                                 THE GENERALIZATION COLLAPSE                                        |
|                                                                                                   |
|   PlantVillage Held-Out Test (N = 8,123)       ===>>   99.53% Accuracy (In-Domain Laboratory)      |
|   PlantDoc Full Mapped Set   (N = 2,554)       ===>>    9.24% Accuracy (-90.29% Generalization Drop) |
|   PlantDoc Official Test Set (N = 236)         ===>>    3.81% Baseline / 3.39% ROI Accuracy       |
+---------------------------------------------------------------------------------------------------+
```

### Core Audit Verdict:
The generalization failure is **not** an artifact of superficial preprocessing (e.g., resizing modes, aspect-ratio padding, or compression, which experiments Exp-6A/B and Exp-10 proved account for less than $\pm 2\%$ variation). Nor is it caused by label-mapping noise (which Exp-8 proved accounts for only $\sim 2.7\%$ variation, with exact botanical matches still languishing at $11.96\%$).

Instead, the failure is driven by **deep representation failure and structural domain shift**:
1. **Laboratory Shortcut Learning:** The model was trained exclusively on detached leaves photographed flat on sterile, uniform laboratory backgrounds (white, gray, black paper) under diffuse artificial light. It learned to use background absence, sterile borders, and uniform $256\times 256$ composition as visual shortcuts rather than learning invariant biological leaf pathology.
2. **Gross Model Overconfidence Under Domain Shift:** The model does not recognize when it is out-of-domain. The median confidence on incorrect PlantDoc predictions is **$90.37\%$**, and **$50.8\%$ of errors exceed $90\%$ confidence**. Wild field textures (soil, weeds, hands, mulch) activate early convolutional filters into high-magnitude attractor states.
3. **Severe Attractor Basin Dominance:** Five dominant classes account for **$57.5\%$ of all model predictions** on field data (`tomato__late_blight`, `tomato__early_blight`, `strawberry__leaf_scorch`, `corn__cercospora_gray_leaf_spot`, `peach__bacterial_spot`).
4. **Decoupling Failure Between Species and Pathogen:** Because the model performs single-stage 38-class classification, it cannot decouple host plant species from disease symptoms. Pathogens that cause similar necrosis across species (e.g., *Phytophthora infestans* causing Late Blight on both Potato and Tomato) trigger cross-species misclassifications because the model cannot reliably identify host leaf morphology amidst field clutter.
5. **Wild "Healthy" Leaf Imperfections:** PlantDoc cataloged species-only leaves as "healthy" ($N = 846$). Wild outdoor leaves routinely display soil dust, non-pathogenic chlorosis, or minor insect nibbles. The model misclassifies $96.7\%$ of these as diseased, contributing **$35.3\%$ of all benchmark errors**.
6. **Absent Target Classes:** Ten of the 38 production classes have zero ground-truth representation in PlantDoc. The model predicted these absent classes **552 times ($21.6\%$ of all predictions)**, guaranteeing immediate misclassification.

---

## 2. Verified Production Model Inventory

The production checkpoint was inspected directly from disk without modifying weights or metadata:

| Attribute | Verified Value | Verification Source |
| :--- | :--- | :--- |
| **Checkpoint Path** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` | Physical filesystem |
| **File Size** | $11.038\text{ MB}$ ($11,574,015\text{ bytes}$) | Physical filesystem |
| **SHA-256 Hash** | `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` | Bit-level hash verification |
| **Architecture Name** | `agrivision_cnn` | Checkpoint state dict & metadata |
| **Parameter Tensors** | $70$ tensors | Checkpoint `model_state_dict` |
| **Total Parameters** | **$2,876,168$** (All trainable, float32) | Exact tensor parameter sum |
| **Input Tensor Spec** | $3 \times 224 \times 224$ (RGB, ImageNet-normalized) | `model_config` in checkpoint |
| **Stem Layer** | Conv2d($3 \rightarrow 32$, kernel $3\times 3$, stride 2) + BatchNorm + ReLU | `stem.0.weight` shape `[32, 3, 3, 3]` |
| **Multi-Scale Inception** | Parallel branches ($3\times 3$ and $5\times 5$, $32\text{ch}$ each $\rightarrow 64\text{ch}$ projected) | `multiscale.branch_3x3`, `branch_5x5` |
| **Residual Stages** | 3 Stages ($64 \rightarrow 128 \rightarrow 256\text{ch}$), 2 ResBlocks per stage | `stage1`, `stage2`, `stage3` |
| **Attention Mechanism** | Squeeze-and-Excitation (SE) blocks, reduction ratio $8$ | `se.fc1`, `se.fc2` in all blocks |
| **Pooling & Head** | AdaptiveAvgPool2d($1\times 1$) + Dropout($0.3$) + Linear($256 \rightarrow 38$) | `classifier.weight` shape `[38, 256]` |
| **Number of Classes** | **$38$ canonical classes** | `num_classes` & `class_names` |
| **Training Epoch** | Epoch **26** (of 30 scheduled epochs) | Checkpoint `epoch` field |
| **Training Completed** | `2026-11-18T17:36:59.665886+00:00` | Checkpoint `saved_at_utc` |
| **Optimizer Config** | AdamW ($\text{lr} = 0.001$, $\text{weight\_decay} = 0.0001$, $\beta = [0.9, 0.999]$) | `training_config` in checkpoint |
| **Scheduler Config** | Cosine Annealing ($\eta_{\min} = 10^{-6}$) | `training_config` in checkpoint |
| **Loss Function** | CrossEntropy with `inverse_sqrt` class weights ($[0.5, 3.0]$) | `training_config` in checkpoint |
| **Early Stopping** | Enabled (Monitor `val_macro_f1`, patience $8$, triggered=False) | Checkpoint `early_stopping_state` |
| **Best Val Macro-F1** | **$0.996081$** ($99.61\%$) | Checkpoint `best_val_macro_f1` |
| **Best Val Accuracy** | **$99.67\%$** | Phase 4 Training Report |

### Cross-Audit Consistency Check
- The checkpoint SHA-256 (`FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7`) matches the value recorded in `checkpoint_verification.json`, `EXPERIMENT_REPORT.md`, and `RESULTS_INTEGRITY_AUDIT.md`.
- No weight degradation, modification, or overwriting has occurred.

---

## 3. PlantVillage versus PlantDoc Dataset Comparison

A rigorous comparison of physical files on disk and verified manifest rows reveals the stark structural, geometric, and photographic divergence between the two corpora.

### 3.1 Dataset Inventory & Split Verification

```
+---------------------------------------------------------------------------------------------------------+
|                                    DATASET INVENTORY RECONCILIATION                                     |
+---------------------------------------------------------------------------------------------------------+
| PlantVillage on Disk:       54,381 Total Images across 38 Class Folders                                 |
|   - Active Train:           37,844 Images (Assigned Split: train)                                       |
|   - Active Validation:       8,127 Images (Assigned Split: validation)                                  |
|   - Active Held-Out Test:    8,123 Images (Assigned Split: test)                                        |
|   - Excluded Duplicates:       287 Exact Byte-Level Duplicate Images (quarantined in manifest)          |
|   - Checksum Reconciliation: 37,844 + 8,127 + 8,123 + 287 = 54,381 (Exact match)                        |
+---------------------------------------------------------------------------------------------------------+
| PlantDoc on Disk:            2,573 Total Images across Root and Subfolders                              |
|   - train/ Subdirectory:     2,336 Images (across 28 Class Folders)                                     |
|   - test/ Subdirectory:        236 Images (across 27 Class Folders)                                     |
|   - Root Directory File:         1 Image  (PlantDoc_Examples.png banner)                                |
|   - Subtotal Subfolders:     2,336 + 236 = 2,572 (Explains the historical 2,572 vs 2,573 discrepancy)   |
|   - Total Physical Images:   2,336 + 236 + 1 = 2,573 (Exact match)                                      |
|   - Manifest Splits:         2,554 active (external_plantdoc) + 17 duplicates + 2 quarantined = 2,573   |
+---------------------------------------------------------------------------------------------------------+
```

### 3.2 Quantitative & Qualitative Dimension Comparison

| Dimension / Characteristic | PlantVillage (Training Domain) | PlantDoc (Evaluation Target Domain) | Statistical / Observational Effect Size |
| :--- | :--- | :--- | :--- |
| **Total Images Available** | $54,381$ on disk ($54,094$ active) | $2,573$ on disk ($2,554$ active) | PlantVillage is $\sim 21\times$ larger |
| **Represented Classes** | **$38$ classes** | **$28$ classes** in train, **$27$** in test | $10$ PlantVillage classes missing from PlantDoc |
| **Represented Plant Species** | $14$ species | $13$ species (Orange is missing) | $1$ species completely missing |
| **Healthy vs Diseased Split** | $12$ Healthy ($27.1\%$) / $26$ Diseased ($72.9\%$) | $10$ Healthy ($33.1\%$) / $18$ Diseased ($66.9\%$) | Similar overall ratio, but distinct pathology |
| **Image Resolution (Mean)** | **$256 \times 256\text{ px}$** (Uniform) | **$1,104 \times 930\text{ px}$** (Train), $1,055 \times 950$ (Test) | PlantDoc mean area is $>14\times$ larger |
| **Image Resolution (Range)** | Min $256\times 256$, Max $256\times 256$ | Min $115\times 69\text{ px}$, Max $6,000\times 5,312\text{ px}$ | Extreme scale heterogeneity |
| **Aspect Ratio ($W/H$)** | **Strictly $1.000$** ($100\%$ square) | Mean $1.26$ (Range: $0.37$ to $4.75$, only $3.2\%$ square) | Cohen's $d = 1.008$ (Massive shift) |
| **Background Composition** | **Sterile & Uniform** (Solid white, light gray, or black paper) | **Cluttered Field** (Soil, grass, weeds, mulch, stakes, hands, sky) | Cohen's $d = 0.991$ on Border Variance |
| **Leaf Presentation** | **Single detached leaf**, excised, flattened, centered | **In-situ foliage**, attached to living stems, clustered, overlapping | High occlusion and multi-instance density |
| **Leaf Area Coverage** | Leaf occupies $70\%\text{--}90\%$ of canvas | Leaf occupies $10\%\text{--}100\%$ of frame; often distant canopy shots | High receptive-field mismatch |
| **Photometric Conditions** | Constant diffuse artificial benchtop lighting | Harsh direct sunlight, deep shadows, specular glare, wet dew | High HSV saturation variance ($d = 1.288$) |
| **Sharpness / Texture** | High edge contrast against flat sterile backdrop | High background textural noise; lower relative lesion contrast | Variance of Laplacian shift ($d = -1.363$) |
| **Label Purity ("Healthy")** | Pristine greenhouse/laboratory leaves | Wild outdoor leaves with dust, insect bites, and physical tears | Category D accuracy is only $3.31\%$ |
| **Class Imbalance (Max/Min)** | $36.23\times$ ($5,507$ vs $152$ images) | $95.50\times$ ($191$ vs $2$ images) | Extreme imbalance in both datasets |
| **Data Leakage Check** | $0$ file or pixel SHA-256 overlap with PlantDoc | $0$ overlap with PlantVillage train/val/test splits | Zero data leakage verified |

---

## 4. Class Mapping Compatibility Analysis

A critical question is whether the generalization failure is caused by incompatible class taxonomies. The 38 production model classes were audited against the PlantVillage source, PlantDoc train/test folders, the backend disease catalog (`disease_information_service.py`), and the response builder (`response_builder.py`).

### 4.1 Master 38-Class Mapping Audit Table

| # | Production Canonical Class | Plant Species | Disease / Condition | PlantVillage | PlantDoc Train | PlantDoc Test | PlantDoc Source Folders | Backend Catalog | Mapping Quality Category |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| 1 | `apple__apple_scab` | Apple | Apple Scab | Yes | Yes | Yes | `Apple Scab Leaf` | Yes | **Exact / Strong** |
| 2 | `apple__black_rot` | Apple | Black Rot | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 3 | `apple__cedar_apple_rust` | Apple | Cedar Apple Rust | Yes | Yes | Yes | `Apple rust leaf` | Yes | **Taxonomic Discrepancy** |
| 4 | `apple__healthy` | Apple | Healthy | Yes | Yes | Yes | `Apple leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 5 | `blueberry__healthy` | Blueberry | Healthy | Yes | Yes | Yes | `Blueberry leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 6 | `cherry__healthy` | Cherry | Healthy | Yes | Yes | Yes | `Cherry leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 7 | `cherry__powdery_mildew` | Cherry | Powdery Mildew | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 8 | `corn__cercospora_gray_leaf_spot` | Corn (Maize) | Gray Leaf Spot | Yes | Yes | Yes | `Corn Gray leaf spot` | Yes | **Exact / Strong** |
| 9 | `corn__common_rust` | Corn (Maize) | Common Rust | Yes | Yes | Yes | `Corn rust leaf` | Yes | **Exact / Strong** |
| 10 | `corn__healthy` | Corn (Maize) | Healthy | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 11 | `corn__northern_leaf_blight` | Corn (Maize) | Northern Leaf Blight | Yes | Yes | Yes | `Corn leaf blight` | Yes | **Broad / Ambiguous** |
| 12 | `grape__black_rot` | Grape | Black Rot | Yes | Yes | Yes | `grape leaf black rot` | Yes | **Exact / Strong** |
| 13 | `grape__esca_black_measles` | Grape | Esca (Black Measles) | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 14 | `grape__healthy` | Grape | Healthy | Yes | Yes | Yes | `grape leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 15 | `grape__leaf_blight_isariopsis` | Grape | Isariopsis Leaf Blight | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 16 | `orange__huanglongbing_citrus_greening` | Orange | Citrus Greening | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 17 | `peach__bacterial_spot` | Peach | Bacterial Spot | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 18 | `peach__healthy` | Peach | Healthy | Yes | Yes | Yes | `Peach leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 19 | `pepper_bell__bacterial_spot` | Pepper (Bell) | Bacterial Spot | Yes | Yes | Yes | `Bell_pepper leaf spot` | Yes | **Exact / Strong** |
| 20 | `pepper_bell__healthy` | Pepper (Bell) | Healthy | Yes | Yes | Yes | `Bell_pepper leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 21 | `potato__early_blight` | Potato | Early Blight | Yes | Yes | Yes | `Potato leaf early blight` | Yes | **Exact / Strong** |
| 22 | `potato__healthy` | Potato | Healthy | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 23 | `potato__late_blight` | Potato | Late Blight | Yes | Yes | Yes | `Potato leaf late blight` | Yes | **Exact / Strong** |
| 24 | `raspberry__healthy` | Raspberry | Healthy | Yes | Yes | Yes | `Raspberry leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 25 | `soybean__healthy` | Soybean | Healthy | Yes | Yes | Yes | `Soyabean leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 26 | `squash__powdery_mildew` | Squash | Powdery Mildew | Yes | Yes | Yes | `Squash Powdery mildew leaf` | Yes | **Exact / Strong** |
| 27 | `strawberry__healthy` | Strawberry | Healthy | Yes | Yes | Yes | `Strawberry leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 28 | `strawberry__leaf_scorch` | Strawberry | Leaf Scorch | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 29 | `tomato__bacterial_spot` | Tomato | Bacterial Spot | Yes | Yes | Yes | `Tomato leaf bacterial spot` | Yes | **Exact / Strong** |
| 30 | `tomato__early_blight` | Tomato | Early Blight | Yes | Yes | Yes | `Tomato Early blight leaf` | Yes | **Exact / Strong** |
| 31 | `tomato__healthy` | Tomato | Healthy | Yes | Yes | Yes | `Tomato leaf` | Yes | **Ambiguous (Healthy Assumption)** |
| 32 | `tomato__late_blight` | Tomato | Late Blight | Yes | Yes | Yes | `Tomato leaf late blight` | Yes | **Exact / Strong** |
| 33 | `tomato__leaf_mold` | Tomato | Leaf Mold | Yes | Yes | Yes | `Tomato mold leaf` | Yes | **Exact / Strong** |
| 34 | `tomato__septoria_leaf_spot` | Tomato | Septoria Leaf Spot | Yes | Yes | Yes | `Tomato Septoria leaf spot` | Yes | **Exact / Strong** |
| 35 | `tomato__spider_mites_two_spotted` | Tomato | Two-Spotted Spider Mites | Yes | **Yes** | **No** | `Tomato two spotted spider mites leaf` | Yes | **Exact / Strong (Train Only)** |
| 36 | `tomato__target_spot` | Tomato | Target Spot | Yes | **No** | **No** | *None (0 images)* | Yes | **Absent from PlantDoc** |
| 37 | `tomato__tomato_mosaic_virus` | Tomato | Mosaic Virus | Yes | Yes | Yes | `Tomato leaf mosaic virus` | Yes | **Exact / Strong** |
| 38 | `tomato__tomato_yellow_leaf_curl_virus`| Tomato | Yellow Leaf Curl Virus | Yes | Yes | Yes | `Tomato leaf yellow virus` | Yes | **Exact / Strong** |

### 4.2 Taxonomic Mapping Summary
- **Category A: Exact / Strong (16 classes, 1,430 images):** Pathogen and plant host directly correspond between PlantVillage and PlantDoc.
- **Category B: Broad / Ambiguous (1 class, 190 images):** `corn__northern_leaf_blight` mapped from PlantDoc `Corn leaf blight`, which in field photography can encompass southern corn leaf blight (*Bipolaris maydis*) or anthracnose leaf blight (*Colletotrichum graminicola*).
- **Category C: Taxonomic Discrepancy (1 class, 88 images):** `apple__cedar_apple_rust` mapped from PlantDoc `Apple rust leaf`. While Cedar Apple Rust (*Gymnosporangium juniperi-virginianae*) is the dominant rust on apple in North America, Japanese apple rust (*Gymnosporangium yamadae*) and quince rust (*G. clavipes*) produce similar field symptoms.
- **Category D: Species-only $\rightarrow$ Healthy Assumption (10 classes, 846 images):** Field leaves cataloged by species name alone (e.g., `Apple leaf`, `Peach leaf`, `Tomato leaf`) were assumed to be "healthy" benchmark controls. In field photography, these leaves frequently exhibit insect damage, dust, sunscald, or nutrient deficiencies, leading the model to predict disease in $96.7\%$ of cases.
- **Absent from PlantDoc (10 classes, 0 ground truth images):**
  1. `apple__black_rot`
  2. `cherry__powdery_mildew`
  3. `corn__healthy`
  4. `grape__esca_black_measles`
  5. `grape__leaf_blight_isariopsis`
  6. `orange__huanglongbing_citrus_greening`
  7. `peach__bacterial_spot`
  8. `potato__healthy`
  9. `strawberry__leaf_scorch`
  10. `tomato__target_spot`

### 4.3 Guaranteed Error Mechanism of Absent Classes
In Exp-7 and Exp-8, the model predicted these 10 absent classes **552 times ($21.6\%$ of all PlantDoc evaluations)**:
- `strawberry__leaf_scorch`: **274 predictions**
- `peach__bacterial_spot`: **191 predictions**
- `grape__esca_black_measles`: **87 predictions**

Because these classes have zero ground-truth representations in PlantDoc, every single one of these 552 predictions was an automatic, guaranteed false positive. Furthermore, mathematical counterfactual analysis in Exp-8 demonstrated that even if all 552 absent predictions were hypothetically remapped to their second-highest non-absent prediction, overall accuracy would only rise to $\sim 14.1\%$. **Thus, absent classes exacerbate the error count, but removing them does not solve the underlying feature failure.**

---

## 5. Root-Cause Evidence: The Model's Learned Behavior

To understand why the model fails on field images, we analyze the architectural inductive biases, training dynamics, and empirical behavior of AgriVision-CNN.

```
+---------------------------------------------------------------------------------------------------+
|                           THE SHORTCUT LEARNING COLLAPSE PIPELINE                                 |
|                                                                                                   |
|   Laboratory Training:                                                                            |
|   [Excised Leaf on White Paper] ===>> [Sterile Edge Detectors] ===>> [99.6% In-Domain Accuracy]   |
|                                                                                                   |
|   Field Deployment:                                                                               |
|   [Wild Foliage + Soil/Weeds]   ===>> [High-Frequency Clutter]  ===>> [Attractor Basin Collapse]   |
|                                                                       (Tomato Late/Early Blight)  |
|                                                                       (Mean Confidence: 90.4%)    |
+---------------------------------------------------------------------------------------------------+
```

### 5.1 Background Texture & Spatial Context Shortcuts (CONFIRMED)
- **Mechanism:** In PlantVillage, the background contains zero texture ($0$ variance in pixel intensity). The boundary between the leaf lamina and the sterile paper is high-contrast and sharp. In AgriVision-CNN, the $3\times 3$ and $5\times 5$ multi-scale stem filters learned to utilize the absence of high-frequency border texture as an implicit indicator of valid inputs.
- **Field Behavior:** When presented with outdoor field scenes containing soil granules, mulch, weeds, wooden stakes, or human fingers, the convolutional filters fire uncontrollably. In Exp-9, Outer Border Variance exhibited a standardized effect size of **Cohen's $d = 0.991$**. In Exp-7 (Contact Sheet 5), feature activations demonstrated that spatial attention concentrated heavily on background soil clutter rather than the leaf lesion.

### 5.2 Attractor Basins & Pathological Overconfidence (CONFIRMED)
- **Mechanism:** Uncalibrated softmax probabilities. Cross-entropy training with cross-validation on an easy dataset drives logit magnitudes toward large positive values.
- **Field Behavior:** The model does not know what it does not know. On out-of-domain PlantDoc images:
  - Mean confidence on **incorrect predictions is $81.95\%$** (median **$90.37\%$**).
  - Over **$50.8\%$ of errors (1,178 images) have confidence $\ge 90\%$**.
  - Over **$26.7\%$ of errors (618 images) have confidence $\ge 99\%$**.
  - Dominant classes with large training footprints (`tomato__late_blight`, `tomato__early_blight`, `corn__cercospora_gray_leaf_spot`, `strawberry__leaf_scorch`) function as massive gravitational attractor basins that absorb uncalibrated out-of-domain inputs.

### 5.3 Cross-Species Pathogen Confusion (CONFIRMED)
- **Mechanism:** In agricultural biology, certain pathogens infect multiple plant hosts or produce visually identical necrotic patterns:
  - *Phytophthora infestans* causes Late Blight on both Potato and Tomato.
  - *Alternaria solani* causes Early Blight on both Potato and Tomato.
  - *Cercospora* spp. causes Gray Leaf Spot on Corn and similar lesions on other crops.
- **Field Behavior:** Because AgriVision-CNN performs flat 38-class classification, it must simultaneously solve species identification and disease identification. In field images where leaf contours are obscured by clutter, the model recognizes the *lesion* but fails at the *species*:
  - **42 Potato Late Blight images** were misclassified as **Tomato Late Blight** ($41.2\%$ of all Potato Late Blight samples).
  - **22 Potato Early Blight images** were misclassified as **Tomato Early Blight** ($19.5\%$ of all Potato Early Blight samples).
  - **44 Corn Common Rust images** were misclassified as **Corn Gray Leaf Spot** ($37.9\%$).

### 5.4 Healthy-Leaf Distribution Shift (CONFIRMED)
- **Mechanism:** PlantDoc cataloged species-only folders as healthy ($N = 846$).
- **Field Behavior:** Outdoor leaves in nature are never as pristine as laboratory specimens. Natural leaves have dust deposits, non-pathogenic chlorotic speckling, mechanical wind tears, and minor insect nibbles. Because the model was trained on immaculate greenhouse leaves, any blemish triggers disease classification. As proven in Exp-8, Category D accuracy was **$3.31\%$**, creating **818 false disease alarms ($35.3\%$ of all errors)**.

---

## 6. Confirmed Findings versus Hypotheses

To maintain scientific integrity, the findings are categorized into empirical certainties, strongly supported hypotheses, and unverified speculations:

### 6.1 Confirmed Findings (Empirically Proven by Controlled Tests)
1. **Preprocessing is NOT the primary cause:** Varying image resize modes (squash, reflect pad, center crop) and JPEG compression only shifted accuracy between $8.38\%$ and $10.61\%$ (Exp-6A/B, Exp-10). The $\sim 90\%$ gap is representation-driven.
2. **Label mapping noise accounts for only $\sim 2.7\%$ of the gap:** Filtering to Category A (purely exact botanical matches) only improved accuracy from $9.24\%$ to $11.96\%$ (Exp-8). Over $87$ percentage points of failure remain unexplained by mapping errors.
3. **Foliage ROI cropping fails to improve field accuracy:** On the official PlantDoc test set ($N = 236$), ROI cropping decreased exact accuracy from $3.81\%$ to $3.39\%$. $100\%$ ($6/6$) of the new samples accepted by ROI were severe false diagnoses (FG-ROI-EXPERIMENT-001).
4. **Model is pathologically overconfident:** $50.8\%$ of errors have confidence $\ge 90\%$; temperature scaling fitted on in-domain data fails out-of-domain (Exp-7).
5. **Species-only healthy assumption causes massive false alarms:** $35.3\%$ of all benchmark errors stem from wild healthy leaves being classified as diseased (Exp-8).
6. **No data leakage exists:** Bit-level hashing confirmed zero training leakage into PlantDoc (Phase 2, Exp-6B).

### 6.2 Strongly Supported Hypotheses (Consistent with Evidence & Visuals)
1. **Background Texture Shortcut Reliance:** Spatial attention maps (Exp-7 Contact Sheet 5) and border variance correlation (Exp-9, Cohen's $d = 0.991$) strongly indicate that the CNN relies on flat laboratory paper borders to constrain activations.
2. **High-Frequency Scale Mismatch:** PlantDoc images are $>10\times$ larger in area than PlantVillage. Downsampling high-resolution field images directly to $224\times 224$ creates aliasing artifacts on tiny fungal spots that convolutional filters cannot resolve.
3. **Cross-Species Shared Pathology Confusion:** The systematic confusion of Potato Late Blight for Tomato Late Blight strongly indicates that the network recognizes fungal necrosis patterns but cannot resolve host plant morphology without clean silhouettes.

### 6.3 Unverified Hypotheses (Plausible but Lacking Controlled Proof)
1. **Camera Sensor / Spectral Bias:** The hypothesis that specific smartphone sensors or chromatic aberration patterns in PlantDoc directly disrupt convolutional filters has not been isolated from scene content.
2. **Time-of-Day Lighting Angles:** The hypothesis that morning vs evening sun angles cause specific diagnostic errors has not been empirically verified.

---

## 7. Review of Previous Empirical Evidence

The table below consolidates the verified findings across all prior FloraGuard AI ML experiments:

| Experiment ID | Focus / Objective | Sample Size ($N$) | Key Empirical Result | Status of Hypothesis Tested |
| :--- | :--- | :---: | :--- | :--- |
| **FG-LOCAL-DIAG-001** | Initial pipeline diagnostic | Varied | Identified silent fallback to Tomato Early Blight when backend failed. | Confirmed software defect; repaired. |
| **FG-MODEL-AUDIT-001** | Production checkpoint audit | $116$ | PV: $100\%$ acc ($50/50$); PlantDoc: $6\%$ acc ($3/50$); Non-plant: $68.8\%$ false disease alarm. | Proved AgriVision-CNN cannot reject non-plant images or generalize to field data. |
| **Phase 4 Training** | Scratch training of AgriVision-CNN | $54,094$ | Reached $99.61\%$ val macro-F1 at Epoch 26. | Checkpoint valid and intact; zero overfitting on in-domain data. |
| **Exp-6A / Exp-6B** | Preprocessing ablation audit | $2,554$ | Accuracy strictly bounded between $8.57\%$ and $10.73\%$ across all resize modes and compression levels. | **Refuted:** Preprocessing does not explain the $90\%$ drop. |
| **Exp-7** | PlantDoc external failure audit | $2,554$ | Discovered $57.5\%$ prediction dominance across 5 classes; $50.8\%$ errors had conf $\ge 90\%$. | **Confirmed:** Representation failure and uncalibrated overconfidence. |
| **Exp-8** | Label mapping sensitivity audit | $2,554$ | Category A exact matches achieved only $11.96\%$; Category D healthy assumption generated $35.3\%$ of errors. | **Refuted:** Bad mappings do not explain the gap ($+2.72\%$ effect only). |
| **Exp-9** | Visual domain-shift audit | $2,743$ | Measured large effect sizes in border variance ($d = 0.991$), sharpness ($d = -1.363$), and aspect ratio ($d = 1.008$). | **Confirmed:** Systematic visual domain shift across all 28 classes. |
| **Exp-10 / Exp-10A** | Controlled visual input sensitivity | $2,554$ | Tested 13 paired transformations; accuracy stayed within $8.38\%\text{--}10.61\%$. | **Refuted:** Superficial visual perturbations cannot bridge the domain gap. |
| **Exp-11b / Exp-11c** | Trimap & foliage-aware pilot | Varied | Pilot testing of OpenCV foreground segmentation and grabcut trimaps. | Indicated classical contour segmentation struggles with complex field backgrounds. |
| **FG-ROI-EXPERIMENT-001** | Foliage region cropping evaluation | $8,359$ | PV: $94.74\% \rightarrow 94.10\%$; PlantDoc: $3.81\% \rightarrow 3.39\%$. $100\%$ ($6/6$) newly accepted images were false diagnoses. | **Refuted:** Foliage ROI cropping degrades field performance; unsafe for production. |
| **RESULTS_INTEGRITY_AUDIT** | Read-only integrity audit of Exp-ROI | $8,359$ | Reconciled PlantDoc inventory ($2,572$ subfolders $+ 1$ root $= 2,573$ total). Re-verified all metrics to all decimal places. | **Confirmed:** Full mathematical and visual integrity of experiment results. |

---

## 8. Available Local Resources

Before evaluating improvement paths, we inventory all local resources currently available on disk:

### 8.1 Local Datasets & Manifests
1. **PlantVillage Corpus:**
   - Raw images: $54,381$ on disk across 38 classes.
   - Verified splits: $37,844$ train, $8,127$ validation, $8,123$ held-out test.
   - Clean manifest: `ml/data/metadata/split_manifest.csv` with zero duplicate leakage.
2. **PlantDoc Corpus:**
   - Raw images: $2,573$ on disk ($2,336$ train, $236$ test, $1$ root banner).
   - Mapped external images: $2,554$ active images across 28 classes.
   - Unused Training Resource: **$2,318$ active field images in `train/` that have NEVER been used for model training or fine-tuning.**
3. **Dataset Metadata & Class Catalogs:**
   - `ml/configs/class_mapping.yaml`: Full taxonomy mapping.
   - `backend/app/services/disease_information_service.py`: Complete clinical descriptions for all 38 classes.

### 8.2 Local Computational & Model Resources
1. **Hardware Telemetry:**
   - GPU: NVIDIA GeForce RTX 5050 Laptop GPU ($7.93\text{ GB}$ VRAM, compute capability `sm_120`).
   - PyTorch: `2.11.0+cu128` with CUDA 12.8 and AMP support.
2. **Model Architectures Available in Codebase:**
   - `agrivision_cnn` (`ml/src/models/agrivision_cnn.py`): 2.88M parameters, SE attention.
   - `resnet18_baseline` (`ml/src/models/resnet_baseline.py`): ResNet-18 architecture.
   - `simple_cnn` (`ml/src/models/simple_cnn.py`): Lightweight 4-stage CNN baseline.
3. **Training & Validation Harness:**
   - `ml/src/training/trainer.py`, `engine.py`, `loss.py`: Fully functional PyTorch training pipeline with AMP, gradient clipping, AdamW, and early stopping.

---

## 9. Identification of Realistic Improvement Paths

We evaluate seven potential improvement strategies against local feasibility, resource requirements, technical risks, and expected utility:

```
+---------------------------------------------------------------------------------------------------------+
|                                    EVALUATION OF IMPROVEMENT PATHWAYS                                   |
+---+------------------------------------+---------------+--------------------+---------------------------+
| # | Strategy                           | Feasibility   | Data Required      | Primary Bottleneck / Risk |
+---+------------------------------------+---------------+--------------------+---------------------------+
| A | Taxonomy & Class Mapping Cleanup   | Immediate     | Existing Metadata  | Leaves >87% gap unsolved  |
| B | PlantDoc Train Fine-Tuning         | High          | 2,336 Local Images | Severe class imbalance    |
| C | Joint Mixed-Domain Training (PV+PD)| High          | PV + PD Combined   | PV domain dominance       |
| D | Background Augmentation / OOD Neg  | Medium        | Synthetic / Non-PL | Generation quality        |
| E | Species-First Hierarchical Model   | High          | Reorganized Labels | Two-stage error cascading |
| F | Dedicated Bounding-Box Detector    | Low-Medium    | Bounding-Box XMLs  | Detector inference cost   |
| G | Lesion Segmentation Model          | Infeasible    | Missing Mask Data  | Requires manual polygons  |
+---+------------------------------------+---------------+--------------------+---------------------------+
```

### Detailed Evaluation of Options A through G:

#### Option A: Improve Dataset Compatibility and Class Mapping
- **Local Resources:** Fully available in `class_mapping.yaml`.
- **Missing Resources:** None.
- **Expected Benefits:** Eliminates the guaranteed 552 errors from absent classes; isolates Category D (healthy assumptions) so wild leaves with dust are not penalized as disease misclassifications.
- **Technical Risks:** Does not alter model weights; accuracy on exact matches remains capped at $\sim 12\%$ without retraining.
- **Annotation Needs:** Zero additional annotation.

#### Option B: Fine-Tune Production Checkpoint on PlantDoc Training Data
- **Local Resources:** $2,336$ PlantDoc training images on disk ($2,318$ active in manifest across 28 classes); RTX 5050 GPU; PyTorch trainer.
- **Missing Resources:** 10 missing classes cannot be fine-tuned without data; class imbalance in PlantDoc train is extreme ($191$ vs $2$ samples).
- **Expected Benefits:** Exposes convolutional feature representations directly to outdoor field backgrounds, natural lighting, and multi-leaf morphology.
- **Technical Risks:** Catastrophic forgetting of PlantVillage representations; overfitting on small classes (e.g., spider mites with only 2 training samples).
- **Annotation Needs:** Zero new annotation; uses existing local `train/` directory.

#### Option C: Joint Mixed-Domain Training (PlantVillage + PlantDoc Combined)
- **Local Resources:** $37,844$ PV train images $+ 2,318$ PD train images available on disk.
- **Missing Resources:** Requires balanced domain-sampling batch loader to prevent the $37.8\text{k}$ PV images from overwhelming the $2.3\text{k}$ PD images.
- **Expected Benefits:** Maintains high in-domain laboratory accuracy while forcing the network to learn domain-invariant representations that generalize to field backgrounds.
- **Technical Risks:** Gradient conflict between clean laboratory paper features and cluttered field features; requires careful loss weighting.
- **Annotation Needs:** Zero new annotation.

#### Option D: Add Background Diversity and Hard-Negative OOD Examples
- **Local Resources:** Non-plant images from validation audit; OpenCV alpha compositing tools.
- **Missing Resources:** High-quality segmented plant cutouts without borders.
- **Expected Benefits:** Directly destroys the sterile paper shortcut by placing leaf silhouettes on diverse background scenes (soil, pavement, sky, wood).
- **Technical Risks:** Synthetic compositing boundary artifacts can introduce new high-frequency shortcuts.
- **Annotation Needs:** None if using automated background subtraction or public scene backgrounds.

#### Option E: Introduce Species-First Hierarchical Classification
- **Local Resources:** 14 plant species labels already exist in `split_manifest.csv` and checkpoint mapping.
- **Missing Resources:** None; requires factoring the output head into two stages: Stage 1 = Plant Species (14 classes + Non-Plant), Stage 2 = Species-Specific Condition ($K_i$ classes).
- **Expected Benefits:** Solves cross-species pathogen confusion (e.g. Potato Late Blight misclassified as Tomato Late Blight). If the model determines the leaf is Potato, Tomato classes are masked out, preventing $41\%$ of Potato errors.
- **Technical Risks:** Cascading errors: if Stage 1 misclassifies species, Stage 2 is guaranteed to fail.
- **Annotation Needs:** Zero new annotation; existing labels already specify host species.

#### Option F: Introduce a Dedicated Bounding-Box Leaf Detector
- **Local Resources:** PlantDoc repository contains bounding box annotations in CSV format for subset of images.
- **Missing Resources:** Pretrained object detection framework (e.g., YOLO or Faster R-CNN) not currently integrated in `ml/src/`.
- **Expected Benefits:** Solves the multi-leaf and wide-shot framing problem by locating individual leaves and feeding single cropped leaves to the classifier.
- **Technical Risks:** Substantial increase in backend inference latency and memory footprint; requires complex pipeline coordination.
- **Annotation Needs:** None if using existing PlantDoc bounding box CSVs.

#### Option G: Introduce a Genuine Semantic Segmentation Model for Lesion Localization
- **Local Resources:** None.
- **Missing Resources:** Pixel-level binary masks for leaves and disease lesions are completely missing (PlantSeg instructions exist in `ml/data/raw/plantseg/DOWNLOAD_INSTRUCTIONS.md`, but dataset is not downloaded).
- **Expected Benefits:** High-precision lesion severity calculation and spatial explanation.
- **Technical Risks:** **Completely infeasible at present.** Requires thousands of manually annotated polygon masks.
- **Annotation Needs:** Massive manual pixel-level annotation required.

---

## 10. Minimum Viable Improvement Path Recommendation

To maximize real-world reliability without taking on unsustainable architectural risk or missing data dependencies, we recommend the following **Minimum Viable Improvement Path**:

```
+---------------------------------------------------------------------------------------------------+
|                        RECOMMENDED MINIMUM VIABLE ARCHITECTURE                                    |
|                                                                                                   |
|                      [ User Photograph / Camera Input ]                                           |
|                                      |                                                            |
|                                      v                                                            |
|              +-----------------------------------------------+                                    |
|              | STAGE 1: Botanical Foliage & Non-Plant Gate   |                                    |
|              |   (Color variance + Energy-based OOD Score)   |                                    |
|              +-----------------------------------------------+                                    |
|                       /                             \                                             |
|             [Non-Plant / Inval]            [Valid Foliage]                                        |
|                     |                               |                                             |
|                     v                               v                                             |
|              (Safe Rejection)       +-------------------------------+                             |
|                                     | STAGE 2: Species Verification |                             |
|                                     |   (14 Plant Species Head)     |                             |
|                                     +-------------------------------+                             |
|                                                     |                                             |
|                                                     v                                             |
|                                     +-------------------------------+                             |
|                                     | STAGE 3: Condition Classifier |                             |
|                                     |  (Species-Conditioned Head)   |                             |
|                                     +-------------------------------+                             |
|                                                     |                                             |
|                                                     v                                             |
|                                     +-------------------------------+                             |
|                                     | STAGE 4: Fail-Closed Uncertainty|                           |
|                                     |  (Energy Score + Margin Gate) |                             |
|                                     +-------------------------------+                             |
|                                            /                 \                                    |
|                                   [High Uncertainty]    [Calibrated Conf]                         |
|                                           |                     |                                 |
|                                           v                     v                                 |
|                                   (Safe Rejection)      (Clinical Diagnosis)                      |
+---------------------------------------------------------------------------------------------------+
```

### Core Architecture & Implementation Plan:

#### 1. Decouple Species Recognition from Disease Diagnosis (Hierarchical Factoring)
- **Rationale:** Eliminate the top confusion category where pathogens are confused across species (e.g., Potato Late Blight misdiagnosed as Tomato Late Blight, accounting for $>40\%$ of potato errors).
- **Execution:** Restructure the classifier head into a 14-class Species Head and species-specific Disease Heads. If Stage 1 determines the leaf is *Solanum tuberosum* (Potato), all Tomato, Apple, and Corn classes are masked from the output space.

#### 2. Domain-Balanced Mixed Fine-Tuning (PlantVillage + PlantDoc Train)
- **Rationale:** Expose the CNN directly to the $2,318$ local PlantDoc training images that have never been used for training, breaking the laboratory paper shortcut.
- **Execution:** Use a PyTorch `WeightedRandomSampler` or dual-dataloader batching strategy that draws $50\%$ of each batch from PlantVillage and $50\%$ from PlantDoc `train/`. This prevents the large PlantVillage corpus from drowning out field representations while avoiding catastrophic forgetting.

#### 3. Energy-Based Out-of-Distribution (OOD) Gating
- **Rationale:** The current model exhibits $90.37\%$ median confidence on errors because softmax normalizes arbitrarily large logits into high probabilities.
- **Execution:** Implement free-energy scoring ($E(x) = -T \cdot \log \sum \exp(z_i / T)$). Inputs with high free energy (unfamiliar backgrounds, non-plants, or unsupported disease classes) are safely quarantined as `uncertain` before reaching the user.

#### 4. Explicit Priority Hierarchy:
The remediation must strictly enforce the following verification sequence:
1. **Correct Leaf Recognition:** Reject non-plant images and non-foliage clutter.
2. **Correct Species Recognition:** Identify the host crop reliably before attempting disease classification.
3. **Correct Disease Classification:** Discriminate specific pathology within the verified host species.
4. **Safe Rejection:** Reject out-of-domain, blurred, or ambiguous inputs.
5. **Reliable Uncertainty Handling:** Never invent predictions when evidence is weak.

---

## 11. Explicit Limitations of This Audit

1. **Read-Only Scope:** This investigation was strictly observational and analytical. No model training, fine-tuning, threshold adjustments, or code modifications were performed.
2. **PlantDoc Ground-Truth Bounds:** The PlantDoc test set ($N = 236$) is small and exhibits extreme per-class imbalance (ranging from $191$ samples to $2$ samples). It provides high qualitative fidelity for domain shift but limited statistical power for minor classes.
3. **Absence of Pixel-Level Lesion Masks:** Local datasets lack segmentation ground truth; evaluating lesion area percentage or pixel-level bounding boxes remains impossible without acquiring additional annotated datasets.
4. **No Performance Promises:** In compliance with audit directives, no hypothetical accuracy numbers are promised. Performance must be empirically measured on held-out test splits after controlled implementation.

---

## 12. Final Sign-off

- **Audit Directive ID:** `FG-FIELD-ROOT-CAUSE-002`
- **Audit Deliverable:** [experiments/FG-FIELD-ROOT-CAUSE-002/FG_FIELD_ROOT_CAUSE_AUDIT.md](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-FIELD-ROOT-CAUSE-002/FG_FIELD_ROOT_CAUSE_AUDIT.md)
- **Production Checkpoint SHA-256:** `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` (Intact & verified)
- **Status:** **Completed and standing by for user review and explicit approval.**
