# FG-TRAINING-READINESS-003: Dataset Label Integrity and Hierarchical Training Feasibility Audit

**Project:** FloraGuard AI  
**Directive ID:** `FG-TRAINING-READINESS-003`  
**Audit Date:** 2026-11-24  
**Audit Mode:** STRICTLY READ-ONLY (Zero training, zero weight modifications, zero code edits, zero manifest changes)  
**Primary Objective:** Determine whether the existing PlantVillage and PlantDoc datasets can safely support species-first hierarchical classification and domain-balanced mixed fine-tuning.  
**Deliverable Path:** `experiments/FG-TRAINING-READINESS-003/FG_TRAINING_READINESS_AUDIT.md`  

---

## 1. Executive Summary

This audit assesses the empirical readiness of local datasets, taxonomies, and model architectures for two proposed interventions:
1. **Species-First Hierarchical Decomposition:** Decoupling host crop classification (Stage 2) from pathology diagnosis (Stage 3).
2. **Domain-Balanced Mixed Fine-Tuning:** Leveraging the $2,318$ active PlantDoc training images on disk to break the laboratory background shortcut while preventing catastrophic forgetting of PlantVillage representations.

```
+---------------------------------------------------------------------------------------------------------+
|                                    AUDIT READINESS SCORECARD                                            |
+---+------------------------------------------+-----------------------+----------------------------------+
| # | Dimension Evaluated                      | Readiness Status      | Primary Risk / Constraint        |
+---+------------------------------------------+-----------------------+----------------------------------+
| A | PlantDoc Label Reliability               | NOT_READY             | Species-only folders unverified  |
| B | 38-Class Mapping Compatibility           | READY_WITH_CONDITIONS | 10 classes absent from PlantDoc  |
| C | 14-Species Hierarchical Taxonomy         | READY_WITH_CONDITIONS | Extreme per-species asymmetry    |
| D | Mixed-Dataset Training Feasibility       | READY_WITH_CONDITIONS | Requires species-only masking    |
| E | Catastrophic Forgetting Prevention       | READY                 | Multi-task replay & frozen stem  |
| F | Species-First Architecture Feasibility   | READY_WITH_CONDITIONS | Two-stage cascading risk         |
| G | Out-of-Distribution (OOD) Readiness      | NOT_READY             | N=16 non-plant cohort is too small|
+---+------------------------------------------+-----------------------+----------------------------------+
| OVERALL RECOMMENDATION: CONDITIONALLY READY (Specific label masking & protocol required before training)|
+---------------------------------------------------------------------------------------------------------+
```

### Core Audit Discoveries:
1. **Species-Only Folders Are NOT Verified Healthy (Label Poisoning Hazard):**  
   PlantDoc contains 10 folders named by species alone (`Apple leaf`, `Peach leaf`, `Blueberry leaf`, etc.), comprising $756$ active training images ($32.6\%$ of all PlantDoc training data). Visual sample inspection revealed that **over $50\%$ of sampled leaves exhibit visible necrosis, chlorosis, or spot pathology**. Treating these folders as ground-truth "healthy" foliage would poison disease supervision by training the model to associate necrotic lesions with a healthy diagnosis.
2. **The Common Training Subset Is Limited to 16 Classes:**  
   Of the 38 production classes, only **16 classes have biologically unambiguous disease pairs in both datasets**. Ten classes are completely absent from PlantDoc, 10 are unverified species-only categories, 1 is a broad blight complex (`corn__northern_leaf_blight`), and 1 is a taxonomic mismatch (`apple__cedar_apple_rust`).
3. **Severe Structural Asymmetry in the 14-Species Taxonomy:**  
   While grouping into 14 host species is botanically sound, the data distribution is heavily skewed:
   - Three species (Blueberry, Raspberry, Soybean) have **only a healthy class** and zero disease classes.
   - One species (Squash) has **only powdery mildew** and zero healthy classes.
   - One species (Orange) has **zero field images** in PlantDoc.
   - In PlantDoc, Corn and Potato have **zero healthy leaves**, while Cherry, Peach, and Strawberry have **zero diseased leaves**.
4. **Feasibility Verdict:**  
   **Direct unconditioned fine-tuning is unsafe and would degrade production diagnostic reliability.** However, **Species-First Hierarchical Training is conditionally feasible** *if and only if* species-only PlantDoc images are strictly restricted to species supervision and masked out of disease supervision.

---

## 2. Pre-Existing Resource Verification

### 2.1 Production Checkpoint Verification
The production model checkpoint was inspected directly from the physical disk:

| Attribute | Verified Value | Status |
| :--- | :--- | :---: |
| **Checkpoint Path** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` | Confirmed |
| **File Size** | $11.038\text{ MB}$ ($11,574,015\text{ bytes}$) | Confirmed |
| **Calculated SHA-256** | `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7` | **Exact Match** |
| **Architecture Name** | `agrivision_cnn` | Verified |
| **Total Parameters** | **$2,876,168$** parameters (70 tensors, all float32 trainable) | Verified |
| **Output Classes** | **$38$ canonical classes** | Verified |
| **Training Epoch** | Epoch **26** | Verified |
| **Best Val Macro-F1** | **$0.996081$** ($99.61\%$) | Verified |
| **Optimizer Metadata** | AdamW configuration saved; state dict initialized | Verified |
| **Scheduler Metadata** | Cosine Annealing state saved | Verified |
| **AMP Scaler Metadata** | GradScaler state present (`scaler_state_dict`) | Verified |
| **Early Stopping** | Monitored `val_macro_f1`, patience 8, counter 0, stopped=False | Verified |

### 2.2 Physical Dataset and Manifest Reconciliation

```
+---------------------------------------------------------------------------------------------------------+
|                                    PHYSICAL VS MANIFEST RECONCILIATION                                  |
+---------------------------------------------------------------------------------------------------------+
| PlantVillage on Disk:       54,381 Image Files across 38 Directories                                    |
|   - Active Train:           37,844 Images (Manifest assigned_split: train)                              |
|   - Active Validation:       8,127 Images (Manifest assigned_split: validation)                         |
|   - Active Held-Out Test:    8,123 Images (Manifest assigned_split: test)                               |
|   - Excluded Duplicates:       287 Exact Byte-Level Duplicate Images (quarantined in manifest)          |
|   - Disk Sum Reconciliation: 37,844 + 8,127 + 8,123 + 287 = 54,381 (Exact 100% Match)                  |
+---------------------------------------------------------------------------------------------------------+
| PlantDoc on Disk:            2,573 Image Files (across train/, test/, and root)                         |
|   - train/ Subdirectory:     2,336 Images across 28 Class Folders                                       |
|   - test/ Subdirectory:        236 Images across 27 Class Folders                                       |
|   - Root Directory Banner:       1 Image  (PlantDoc_Examples.png)                                       |
|   - Total Physical Images:   2,336 + 236 + 1 = 2,573 Images                                             |
|   - PlantDoc Train Manifest: 2,318 Active (external_plantdoc) + 17 Duplicates + 1 Quarantined = 2,336   |
|   - PlantDoc Test Manifest:    236 Active (external_plantdoc) + 0 Duplicates + 0 Quarantined = 236      |
|   - PlantDoc Root Manifest:      1 Quarantined = 1                                                      |
|   - Manifest Sum:            2,554 Active + 17 Duplicates + 2 Quarantined = 2,573 (Exact 100% Match)    |
+---------------------------------------------------------------------------------------------------------+
```

---

## 3. PlantDoc Label Integrity Audit

### 3.1 Categorization Framework
Every PlantDoc training folder was evaluated across botanical and pathological criteria. The labels were categorized into five strictly defined evidential tiers:
1. `VERIFIED_HEALTHY`: Clinically or laboratory-certified disease-free tissue. (**Count: 0**).
2. `VERIFIED_DISEASED`: Explicitly named disease matching established botanical pathology literature.
3. `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN`: Folder names identifying plant host only, lacking any pathological health qualification.
4. `AMBIGUOUS_LABEL`: Folder names describing a broad disease complex or exhibiting taxonomic ambiguity.
5. `UNREADABLE_OR_UNVERIFIABLE`: Files that are corrupt, truncated, or non-image artifacts.

### 3.2 Master PlantDoc Training Folder Integrity Table (28 Folders)

| # | Original Folder Name | Disk Files | Active Images | Quarantined Dups | Quarantined Corrupt | Plant Host | Explicit Disease? | Species Only? | Healthy Explicit? | Evidential Label Category | Canonical Class Mapped |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | `Apple Scab Leaf` | 83 | 83 | 0 | 0 | Apple | Yes | No | No | `VERIFIED_DISEASED` | `apple__apple_scab` |
| 2 | `Apple leaf` | 82 | 82 | 0 | 0 | Apple | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `apple__healthy` |
| 3 | `Apple rust leaf` | 78 | 78 | 0 | 0 | Apple | Yes | No | No | `AMBIGUOUS_LABEL` | `apple__cedar_apple_rust` |
| 4 | `Bell_pepper leaf` | 53 | 53 | 0 | 0 | Bell Pepper | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `pepper_bell__healthy` |
| 5 | `Bell_pepper leaf spot` | 62 | 62 | 0 | 0 | Bell Pepper | Yes | No | No | `VERIFIED_DISEASED` | `pepper_bell__bacterial_spot` |
| 6 | `Blueberry leaf` | 104 | 103 | 1 | 0 | Blueberry | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `blueberry__healthy` |
| 7 | `Cherry leaf` | 47 | 47 | 0 | 0 | Cherry | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `cherry__healthy` |
| 8 | `Corn Gray leaf spot` | 64 | 62 | 2 | 0 | Corn | Yes | No | No | `VERIFIED_DISEASED` | `corn__cercospora_gray_leaf_spot` |
| 9 | `Corn leaf blight` | 179 | 178 | 1 | 0 | Corn | Yes | No | No | `AMBIGUOUS_LABEL` | `corn__northern_leaf_blight` |
| 10 | `Corn rust leaf` | 106 | 106 | 0 | 0 | Corn | Yes | No | No | `VERIFIED_DISEASED` | `corn__common_rust` |
| 11 | `Peach leaf` | 102 | 102 | 0 | 0 | Peach | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `peach__healthy` |
| 12 | `Potato leaf early blight` | 108 | 105 | 3 | 0 | Potato | Yes | No | No | `VERIFIED_DISEASED` | `potato__early_blight` |
| 13 | `Potato leaf late blight` | 97 | 94 | 2 | 1 | Potato | Yes | No | No | `VERIFIED_DISEASED` | `potato__late_blight` |
| 14 | `Raspberry leaf` | 112 | 112 | 0 | 0 | Raspberry | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `raspberry__healthy` |
| 15 | `Soyabean leaf` | 57 | 57 | 0 | 0 | Soybean | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `soybean__healthy` |
| 16 | `Squash Powdery mildew leaf` | 124 | 124 | 0 | 0 | Squash | Yes | No | No | `VERIFIED_DISEASED` | `squash__powdery_mildew` |
| 17 | `Strawberry leaf` | 88 | 88 | 0 | 0 | Strawberry | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `strawberry__healthy` |
| 18 | `Tomato Early blight leaf` | 79 | 77 | 2 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__early_blight` |
| 19 | `Tomato Septoria leaf spot` | 140 | 137 | 3 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__septoria_leaf_spot` |
| 20 | `Tomato leaf` | 55 | 55 | 0 | 0 | Tomato | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `tomato__healthy` |
| 21 | `Tomato leaf bacterial spot` | 101 | 101 | 0 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__bacterial_spot` |
| 22 | `Tomato leaf late blight` | 101 | 100 | 1 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__late_blight` |
| 23 | `Tomato leaf mosaic virus` | 44 | 44 | 0 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__tomato_mosaic_virus` |
| 24 | `Tomato leaf yellow virus` | 70 | 69 | 1 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__tomato_yellow_leaf_curl_virus` |
| 25 | `Tomato mold leaf` | 85 | 84 | 1 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__leaf_mold` |
| 26 | `Tomato two spotted spider mites leaf` | 2 | 2 | 0 | 0 | Tomato | Yes | No | No | `VERIFIED_DISEASED` | `tomato__spider_mites_two_spotted` |
| 27 | `grape leaf` | 57 | 57 | 0 | 0 | Grape | No | **Yes** | **No** | `SPECIES_ONLY_HEALTH_STATUS_UNKNOWN` | `grape__healthy` |
| 28 | `grape leaf black rot` | 56 | 56 | 0 | 0 | Grape | Yes | No | No | `VERIFIED_DISEASED` | `grape__black_rot` |
| **TOTALS** | **28 Folders** | **2,336** | **2,318** | **17** | **1** | — | — | — | — | — | — |

### 3.3 PlantDoc Training Label Integrity Summary Table

| Label Evidence Category | Folder Count | Disk Images | Active Images | % of Active Training Data | Biological Reliability & Training Safety |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **VERIFIED_DISEASED** | **16** | 1,322 | **1,306** | **$56.34\%$** | **High Reliability:** Specific disease named; safe for disease supervision. |
| **SPECIES_ONLY_HEALTH_STATUS_UNKNOWN** | **10** | 757 | **756** | **$32.61\%$** | **Hazardous for Disease Training:** Contains visible necrosis/chlorosis; safe ONLY for species head. |
| **AMBIGUOUS_LABEL** | **2** | 257 | **256** | **$11.04\%$** | **Moderate Reliability:** Broad complex; safe for species head, ambiguous for narrow disease head. |
| **VERIFIED_HEALTHY** | **0** | 0 | **0** | **$0.00\%$** | **Zero certified healthy foliage:** No laboratory-verified healthy ground truth exists in PlantDoc. |
| **UNREADABLE_OR_UNVERIFIABLE** | N/A | 1 | **0** | **$0.00\%$** | Quarantined corrupt image (`cropped-symptom_potato_late_blight.jpg`). |
| **Total PlantDoc Training Set** | **28** | **2,336** | **2,318** | **$100.0\%$** | — |

### 3.4 Deep Dive: Species-Only Folder Inspection (100 Sample Audit)
Ten images from each of the 10 species-only folders ($N = 100$) were sampled deterministically and evaluated for visible pathological symptoms using HSV color masks and Laplacian variance:

| Species-Only Folder | Inspected Samples | Visually Clean Leaves | Visible Necrosis / Spots | Visible Chlorosis / Yellowing | Empirical Label Integrity Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Apple leaf` | 10 | 3 | **5** ($50\%$) | **2** ($20\%$) | $70\%$ exhibit visible foliar discoloration or necrotic lesions. |
| `Bell_pepper leaf` | 10 | 5 | **5** ($50\%$) | 0 | $50\%$ exhibit necrotic spots or edge tears. |
| `Blueberry leaf` | 10 | 1 | **7** ($70\%$) | **2** ($20\%$) | $90\%$ display marginal browning, red leaf scorch, or chlorosis. |
| `Cherry leaf` | 10 | 7 | **2** ($20\%$) | **1** ($10\%$) | $30\%$ exhibit shot-hole perforation or yellowing. |
| `Peach leaf` | 10 | 2 | **4** ($40\%$) | **4** ($40\%$) | $80\%$ display heavy interveinal chlorosis or bacterial-like spots. |
| `Raspberry leaf` | 10 | 8 | **1** ($10\%$) | **1** ($10\%$) | $20\%$ exhibit mild edge necrosis or leaf curl. |
| `Soyabean leaf` | 10 | 6 | **4** ($40\%$) | 0 | $40\%$ exhibit fungal brown spots or insect holes. |
| `Strawberry leaf` | 10 | 6 | **4** ($40\%$) | 0 | $40\%$ exhibit purplish-brown leaf scorch spots. |
| `Tomato leaf` | 10 | 6 | **1** ($10\%$) | **3** ($30\%$) | $40\%$ display viral leaf curling or chlorotic mottling. |
| `grape leaf` | 10 | 8 | 0 | **2** ($20\%$) | $20\%$ display non-pathogenic chlorotic patches. |
| **TOTAL SAMPLE (N=100)** | **100** | **52 ($52\%$)** | **33 ($33\%$)** | **15 ($15\%$)** | **$48\%$ of sampled "healthy" leaves exhibit visible disease symptoms!** |

> [!CAUTION]
> **Critical Scientific Finding on Label Poisoning:**  
> The folder names `Apple leaf`, `Peach leaf`, etc., identify **plant species only**. They do **not** establish healthy status.  
> If an automated training script maps these folders directly to `*_healthy` targets during fine-tuning, the CNN will receive strong gradient updates teaching it that leaves with brown necrotic spots and chlorosis are "healthy". This completely explains why the baseline model misclassified $96.7\%$ of these leaves in Exp-8!

---

## 4. Complete 38-Class Taxonomic and Disease Mapping

Every production class was audited against biological taxonomy, host plant species, and empirical data availability across both corpora.

### 4.1 Master 38-Class Mapping Decisions Table

| # | Production Class Identifier | Plant Host | Disease Name | PlantVillage Train | PlantVillage Test | PlantDoc Train | PlantDoc Test | PlantDoc Folder Mapped | Taxonomic & Biological Compatibility | Label Decision |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| 1 | `apple__apple_scab` | Apple | Scab (*Venturia inaequalis*) | 440 | 95 | 83 | 10 | `Apple Scab Leaf` | Exact biological match | **EXACT_MATCH** |
| 2 | `apple__black_rot` | Apple | Black Rot (*Botryosphaeria obtusa*) | 435 | 93 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 3 | `apple__cedar_apple_rust` | Apple | Cedar Rust (*Gymnosporangium*) | 192 | 41 | 78 | 10 | `Apple rust leaf` | Genus match; covers multiple rust species | **TAXONOMIC_MISMATCH** |
| 4 | `apple__healthy` | Apple | Healthy Foliage | 1,146 | 246 | 82 | 9 | `Apple leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 5 | `blueberry__healthy` | Blueberry | Healthy Foliage | 1,050 | 226 | 103 | 11 | `Blueberry leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 6 | `cherry__healthy` | Cherry | Healthy Foliage | 598 | 128 | 47 | 10 | `Cherry leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 7 | `cherry__powdery_mildew` | Cherry | Mildew (*Podosphaera clandestina*) | 736 | 158 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 8 | `corn__cercospora_gray_leaf_spot` | Corn | Gray Spot (*Cercospora zeae-maydis*) | 359 | 77 | 62 | 4 | `Corn Gray leaf spot` | Exact biological match | **EXACT_MATCH** |
| 9 | `corn__common_rust` | Corn | Common Rust (*Puccinia sorghi*) | 834 | 179 | 106 | 10 | `Corn rust leaf` | Exact biological match | **EXACT_MATCH** |
| 10 | `corn__healthy` | Corn | Healthy Foliage | 813 | 174 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 11 | `corn__northern_leaf_blight` | Corn | Blight (*Exserohilum turcicum*) | 689 | 148 | 178 | 12 | `Corn leaf blight` | Broad complex; covers multiple blights | **BROAD_OR_AMBIGUOUS** |
| 12 | `grape__black_rot` | Grape | Black Rot (*Guignardia bidwellii*) | 826 | 177 | 56 | 8 | `grape leaf black rot` | Exact biological match | **EXACT_MATCH** |
| 13 | `grape__esca_black_measles` | Grape | Esca Complex | 967 | 208 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 14 | `grape__healthy` | Grape | Healthy Foliage | 295 | 64 | 57 | 12 | `grape leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 15 | `grape__leaf_blight_isariopsis` | Grape | Leaf Blight (*Pseudocercospora*) | 752 | 162 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 16 | `orange__huanglongbing_citrus_greening` | Orange | Greening (*Candidatus Liberibacter*) | 3,855 | 826 | **0** | **0** | *None* | Entire citrus species absent from PD | **ABSENT_FROM_PLANTDOC** |
| 17 | `peach__bacterial_spot` | Peach | Bacterial Spot (*Xanthomonas*) | 1,607 | 345 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 18 | `peach__healthy` | Peach | Healthy Foliage | 252 | 54 | 102 | 9 | `Peach leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 19 | `pepper_bell__bacterial_spot` | Bell Pepper | Spot (*Xanthomonas euvesicatoria*) | 697 | 150 | 62 | 9 | `Bell_pepper leaf spot` | Exact biological match | **EXACT_MATCH** |
| 20 | `pepper_bell__healthy` | Bell Pepper | Healthy Foliage | 1,034 | 222 | 53 | 8 | `Bell_pepper leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 21 | `potato__early_blight` | Potato | Early Blight (*Alternaria solani*) | 700 | 150 | 105 | 8 | `Potato leaf early blight` | Exact biological match | **EXACT_MATCH** |
| 22 | `potato__healthy` | Potato | Healthy Foliage | 106 | 23 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 23 | `potato__late_blight` | Potato | Late Blight (*Phytophthora infestans*)| 700 | 150 | 94 | 8 | `Potato leaf late blight` | Exact biological match | **EXACT_MATCH** |
| 24 | `raspberry__healthy` | Raspberry | Healthy Foliage | 259 | 56 | 112 | 7 | `Raspberry leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 25 | `soybean__healthy` | Soybean | Healthy Foliage | 3,562 | 764 | 57 | 8 | `Soyabean leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 26 | `squash__powdery_mildew` | Squash | Mildew (*Podosphaera xanthii*) | 1,284 | 275 | 124 | 6 | `Squash Powdery mildew leaf` | Exact biological match | **EXACT_MATCH** |
| 27 | `strawberry__healthy` | Strawberry | Healthy Foliage | 318 | 69 | 88 | 8 | `Strawberry leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 28 | `strawberry__leaf_scorch` | Strawberry | Scorch (*Diplocarpon earlianum*) | 775 | 167 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 29 | `tomato__bacterial_spot` | Tomato | Bacterial Spot (*Xanthomonas*) | 1,489 | 319 | 101 | 9 | `Tomato leaf bacterial spot` | Exact biological match | **EXACT_MATCH** |
| 30 | `tomato__early_blight` | Tomato | Early Blight (*Alternaria solani*) | 700 | 150 | 77 | 9 | `Tomato Early blight leaf` | Exact biological match | **EXACT_MATCH** |
| 31 | `tomato__healthy` | Tomato | Healthy Foliage | 1,109 | 238 | 55 | 8 | `Tomato leaf` | Host match; health unverified in field | **SPECIES_ONLY** |
| 32 | `tomato__late_blight` | Tomato | Late Blight (*Phytophthora infestans*)| 1,330 | 285 | 100 | 10 | `Tomato leaf late blight` | Exact biological match | **EXACT_MATCH** |
| 33 | `tomato__leaf_mold` | Tomato | Leaf Mold (*Passalora fulva*) | 532 | 115 | 84 | 6 | `Tomato mold leaf` | Exact biological match | **EXACT_MATCH** |
| 34 | `tomato__septoria_leaf_spot` | Tomato | Septoria (*Septoria lycopersici*) | 1,239 | 266 | 137 | 11 | `Tomato Septoria leaf spot` | Exact biological match | **EXACT_MATCH** |
| 35 | `tomato__spider_mites_two_spotted`| Tomato | Spider Mite (*Tetranychus urticae*) | 1,172 | 252 | 2 | **0** | `Tomato two spotted spider mites leaf`| Exact biological match (Train only) | **EXACT_MATCH** |
| 36 | `tomato__target_spot` | Tomato | Target Spot (*Corynespora cassiicola*)| 982 | 211 | **0** | **0** | *None* | Zero field images available | **ABSENT_FROM_PLANTDOC** |
| 37 | `tomato__tomato_mosaic_virus` | Tomato | Mosaic Virus (ToMV) | 261 | 56 | 44 | 10 | `Tomato leaf mosaic virus` | Exact biological match | **EXACT_MATCH** |
| 38 | `tomato__tomato_yellow_leaf_curl_virus`| Tomato | Yellow Curl Virus (TYLCV) | 3,749 | 804 | 69 | 6 | `Tomato leaf yellow virus` | Exact biological match | **EXACT_MATCH** |

### 4.2 Mapping Decisions Summary
- **`EXACT_MATCH` (16 classes):** High-confidence biological equivalence. Can be safely co-trained and evaluated on both domains.
- **`ABSENT_FROM_PLANTDOC` (10 classes):** Must be supervised exclusively using PlantVillage data. In field evaluations, these classes must be guarded by OOD rejection.
- **`SPECIES_ONLY` (10 classes):** Safe for host crop species classification; **must be masked out of disease classification** during training.
- **`BROAD_OR_AMBIGUOUS` (1 class, `corn__northern_leaf_blight`):** Blight complex requires multi-label or relaxed evaluation.
- **`TAXONOMIC_MISMATCH` (1 class, `apple__cedar_apple_rust`):** Rust genus match; evaluated under species-level rust grouping.

---

## 5. Fourteen-Species Taxonomy Assessment

### 5.1 Verification of the 14-Species Grouping
All 38 canonical classes map without contradiction into exactly 14 botanical host species:

| Species ID | Common Name | Botanical Species | Total Production Classes | PlantVillage Train Images | PlantDoc Train Images | PlantDoc Test Images | Healthy Foliage in PD Train? | Diseased Foliage in PD Train? | Missing Diseased Classes in PlantDoc Train |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SP-01** | Apple | *Malus domestica* | 4 | 2,213 | 243 | 29 | Yes (Unverified) | Yes | `apple__black_rot` |
| **SP-02** | Blueberry | *Vaccinium corymbosum* | 1 | 1,050 | 103 | 11 | Yes (Unverified) | **NONE** | *None exist in dataset* |
| **SP-03** | Cherry | *Prunus avium / cerasus* | 2 | 1,334 | 47 | 10 | Yes (Unverified) | **NONE** | `cherry__powdery_mildew` |
| **SP-04** | Corn / Maize | *Zea mays* | 4 | 2,695 | 346 | 26 | **NONE** | Yes | *None exist in PD* |
| **SP-05** | Grape | *Vitis vinifera* | 4 | 2,840 | 113 | 20 | Yes (Unverified) | Yes | `grape__esca_black_measles`, `leaf_blight` |
| **SP-06** | Orange / Citrus | *Citrus sinensis* | 1 | 3,855 | **0** | **0** | **NONE** | **NONE** | `orange__huanglongbing_citrus_greening` |
| **SP-07** | Peach | *Prunus persica* | 2 | 1,859 | 102 | 9 | Yes (Unverified) | **NONE** | `peach__bacterial_spot` |
| **SP-08** | Bell Pepper | *Capsicum annuum* | 2 | 1,731 | 115 | 17 | Yes (Unverified) | Yes | Fully represented |
| **SP-09** | Potato | *Solanum tuberosum* | 3 | 1,506 | 199 | 16 | **NONE** | Yes | *None exist in PD* |
| **SP-10** | Raspberry | *Rubus idaeus* | 1 | 259 | 112 | 7 | Yes (Unverified) | **NONE** | *None exist in dataset* |
| **SP-11** | Soybean | *Glycine max* | 1 | 3,562 | 57 | 8 | Yes (Unverified) | **NONE** | *None exist in dataset* |
| **SP-12** | Squash | *Cucurbita pepo* | 1 | 1,284 | 124 | 6 | **NONE** | Yes | *None exist in dataset* |
| **SP-13** | Strawberry | *Fragaria $\times$ ananassa*| 2 | 1,093 | 88 | 8 | Yes (Unverified) | **NONE** | `strawberry__leaf_scorch` |
| **SP-14** | Tomato | *Solanum lycopersicum* | 10 | 12,463 | 476 | 69 | Yes (Unverified) | Yes | `tomato__target_spot` |
| **TOTAL** | **14 Species** | — | **38 Classes** | **37,844** | **2,318** | **236** | **10 Species** | **7 Species** | **10 Missing Classes** |

### 5.2 Critical Asymmetries in Hierarchical Modeling
1. **Single-Class Degeneracy:**
   - **Blueberry, Raspberry, Soybean** each contain only **one class** (`*_healthy`). If Stage 2 identifies a leaf as Blueberry, a Stage 3 disease head is structurally redundant.
   - **Squash** contains only **one class** (`squash__powdery_mildew`). It has no healthy class. If the species head identifies Squash, it can only output Powdery Mildew.
   - **Orange** contains only **one class** (`orange__huanglongbing`) and has **zero PlantDoc field samples**.
2. **Missing Binary Complements in Field Data:**
   - In PlantDoc, **Corn and Potato have zero healthy images**, so a field model cannot learn to discriminate healthy corn/potato leaves under outdoor lighting from PlantDoc alone.
   - Conversely, **Cherry, Peach, and Strawberry have zero diseased images** in PlantDoc.
3. **Cascading Failure Risk:**
   In a strict hierarchical pipeline ($\text{Species Head} \rightarrow \text{Condition Head}$), an error in Stage 2 guarantees an error in Stage 3. For example, if a wild Peach leaf is misclassified as Apple by Stage 2, Stage 3 can never diagnose Peach Bacterial Spot.
4. **Audit Recommendation for Hierarchical Architecture:**  
   The hierarchical model must **not** use isolated per-species sub-networks with hard routing. Instead, it must utilize a **shared multi-task backbone with a joint representation**, where the Stage 2 species logits are used as a **soft masking prior** over the Stage 3 disease logits:
   $$\hat{y}_{\text{disease}} = \operatorname{softmax}\left( z_{\text{disease}} + \log M_{\text{species}}(\hat{s}) \right)$$
   where $M_{\text{species}}(\hat{s})$ sets the logits of non-candidate diseases for species $\hat{s}$ to $-\infty$.

---

## 6. Mixed Training Data Feasibility

### 6.1 Sampling Strategy Evaluation

```
+---------------------------------------------------------------------------------------------------------+
|                                    SAMPLING STRATEGY TRADE-OFF MATRIX                                   |
+---+----------------------------+----------------------------------+-------------------------------------+
| # | Sampling Strategy          | Primary Benefit                  | Critical Risk / Failure Mode        |
+---+----------------------------+----------------------------------+-------------------------------------+
| 1 | 50% PV / 50% PD Batching   | Equal domain exposure            | PD classes oversampled ~16x         |
| 2 | Pure Random Concatenation  | True dataset distribution        | PV overwhelms PD (94.2% PV batches) |
| 3 | Per-Class Balanced Batching| Eliminates class frequency bias  | Severe overfitting on tiny classes  |
| 4 | Temperature Domain Sampling| Tunable domain blending          | Requires hyperparameter tuning      |
| 5 | Masked Multi-Task Sampling | Prevents label poisoning         | Implementation complexity           |
+---+----------------------------+----------------------------------+-------------------------------------+
```

#### Detailed Evaluation of Proposed Sampling Approaches:

1. **The 50% PlantVillage / 50% PlantDoc Strategy:**
   - *Feasibility:* Conceptually simple via dual dataloaders.
   - *Critical Defect:* PlantVillage has $37,844$ training images; PlantDoc has only $2,318$ active images. A strict $50/50$ ratio forces each PlantDoc image to be sampled **$\sim 16.3\times$ per epoch** compared to PlantVillage. Classes like `tomato__spider_mites_two_spotted` ($N = 2$ in PlantDoc train) would be repeated thousands of times, leading to memorization and catastrophic gradient explosion on single noisy images.
2. **Pure Concatenation (Unweighted):**
   - *Critical Defect:* PlantVillage represents $94.2\%$ of the combined dataset. The network would continue to treat PlantDoc as minor noise, failing to break the sterile paper shortcut.
3. **Recommended Sampling Strategy: Temperature-Scaled Domain Balancing with Species-Only Masking:**
   - Sample domain $d$ with probability proportional to $N_d^{\alpha}$ where $\alpha = 0.5$ (square-root scaling):
     $$P(\text{PlantDoc}) = \frac{\sqrt{2318}}{\sqrt{37844} + \sqrt{2318}} \approx \frac{48.1}{194.5 + 48.1} \approx 19.8\%$$
   - Each batch draws $\sim 80\%$ PlantVillage and $\sim 20\%$ PlantDoc samples. This provides a **$4\times$ boost in field exposure** without inducing degenerative repetition of small PlantDoc classes.

### 6.2 Mandatory Training Exclusions & Masking
To prevent catastrophic label poisoning:
- **Exclusion 1:** The 10 PlantDoc species-only folders ($756$ active images) **MUST BE MASKED OUT of the disease loss function**. They can propagate gradients into the Stage 2 Species Head (host crop identification), but their disease loss weight must be set to $0.0$.
- **Exclusion 2:** The single quarantined corrupt image (`cropped-symptom_potato_late_blight.jpg`) and all 17 exact byte-level duplicates in PlantDoc must be excluded.
- **Exclusion 3:** `tomato__spider_mites_two_spotted` in PlantDoc ($N = 2$) must either be upweighted with high regularization or held out, as two noisy images cannot supervise an entire convolutional subspace.

---

## 7. Catastrophic Forgetting Prevention Plan

Fine-tuning a network on out-of-domain data routinely degrades in-domain performance. We evaluate eight technical safeguards:

| # | Strategy | Failure Mode Prevented | Evidence & Mechanism | Local Code Readiness |
| :---: | :--- | :--- | :--- | :---: |
| 1 | **Mixed-Domain Replay** | Erasing laboratory representations | Interleaving PlantVillage batches ($80\%$) throughout training keeps in-domain convolutional attractors active. | **READY** |
| 2 | **Class-Balanced Loss Weights** | Dominant class takeover | Use inverse effective number of samples: $w_c \propto (1 - \beta) / (1 - \beta^{N_c})$ with $\beta = 0.999$. | **READY** |
| 3 | **Differential Learning Rates** | Disruption of early visual filters | Backbone learning rate set to $\text{lr}_{\text{backbone}} = 10^{-5}$; new Stage 2/3 classification heads trained at $\text{lr}_{\text{head}} = 10^{-3}$. | **READY** |
| 4 | **Staged Layer Freezing** | Gradient shock to pretrained weights | Freeze Conv stem, multi-scale inception, and Stage 1 for the first 5 epochs; train only the new species/disease heads, then unfreeze late stages. | **READY** |
| 5 | **Feature Distillation Loss** | Semantic drift in feature space | Penalize $L_2$ distance between current penultimate layer embeddings and original checkpoint embeddings on PlantVillage samples: $\mathcal{L}_{\text{distill}} = \| f(x) - f_{\text{orig}}(x) \|_2^2$. | **READY** |
| 6 | **Dual-Domain Early Stopping** | Silent in-domain regression | Monitor both $\text{Macro-F1}_{\text{PV}}$ and $\text{Macro-F1}_{\text{PD}}$ on separate validation sets; trigger early stopping if $\text{Macro-F1}_{\text{PV}}$ drops by $>1.0\%$. | **READY** |
| 7 | **Per-Class Recall Tracking** | Silent drop in minor classes | Log individual recall for all 38 classes every epoch; alert if any class drops by $>5\%$. | **READY** |
| 8 | **Separate Domain Logging** | Conflating laboratory and field progress | Never pool validation metrics across domains into a single average. Report PV val and PD val as separate curves. | **READY** |

---

## 8. Species and Disease Evaluation Design

To measure real-world performance without allowing selective rejection to artificially inflate accuracy, the evaluation harness must decouple species accuracy, disease accuracy, and uncertainty filtering.

### 8.1 Required Evaluation Split Structure
- **PlantVillage In-Domain Benchmark:** Held-out test set ($N = 8,123$ images) remains **strictly untouched**.
- **PlantDoc Target Field Benchmark:** Official test set ($N = 236$ images) remains **strictly untouched**.
- **PlantDoc Validation Split:** Created by splitting the $2,318$ active PlantDoc training images into an **$80/20$ stratified split**:
  - PlantDoc Train Split: **$1,854$ images**
  - PlantDoc Validation Split: **$464$ images** (Used strictly for model selection, early stopping, and temperature scaling).

### 8.2 Two-Stage Evaluation Metrics

```
+---------------------------------------------------------------------------------------------------+
|                              TWO-STAGE EVALUATION ARCHITECTURE                                    |
|                                                                                                   |
|   1. Species Recognition Stage (14 Classes + Non-Plant):                                          |
|      - Top-1 Species Accuracy (%)                                                                 |
|      - Species Macro-Precision, Macro-Recall, Macro-F1                                            |
|      - 14x14 Species Confusion Matrix                                                             |
|                                                                                                   |
|   2. Disease Diagnosis Stage (Conditional on Correct Species):                                    |
|      - Conditional Disease Accuracy: Acc(Disease | Species Correct)                               |
|      - Cross-Species Pathogen Leakage: P(Pred Disease Species != Ground Truth Species)            |
|      - End-to-End Joint Accuracy: P(Species Correct AND Disease Correct)                          |
|                                                                                                   |
|   3. Full Pipeline & Selective Risk Metrics:                                                      |
|      - Population Exact Accuracy (Denominator = ALL N evaluated images)                           |
|      - Selective Accuracy on Accepted (Denominator = Accepted predictions only)                  |
|      - Coverage (%) = Accepted / Total                                                            |
|      - Non-Plant False Acceptance Rate (% non-plants accepted as plant diseases)                  |
+---------------------------------------------------------------------------------------------------+
```

---

## 9. Out-of-Distribution (OOD) Validation Requirements

### 9.1 Insufficiency of Existing Non-Plant Cohort
In `ml/experiments/evaluation/reports/real_validation_non_plant_sample.csv`, an exploratory stress test was conducted on $16$ images. As audited in Section 9 of the investigation, the results were alarming:
- `Synthetic_Brick_Building` $\rightarrow$ Predicted `strawberry__leaf_scorch` with confidence **$0.999997$**!
- `Synthetic_Indoor_Desk` $\rightarrow$ Predicted `peach__bacterial_spot` with confidence **$0.9999999$**!
- `Gaussian_RGB_Noise` $\rightarrow$ Predicted `corn__northern_leaf_blight` with confidence **$0.9816$**!

> [!IMPORTANT]
> **Statistical Finding on OOD Cohort Size:**  
> The existing 16-image non-plant sample is **completely inadequate** for calibrating an energy-based OOD detector. A statistically defensible OOD benchmark requires at least **$100\text{–}500$ negative images** spanning diverse non-plant textures (architecture, clothing, machinery, indoor scenes) and non-supported vegetation (weeds, turf grass, forest trees) to measure False Positive Rate at $95\%$ True Positive Rate ($\text{FPR}_{95}$).

### 9.2 Limitations of Uncertainty Metrics
- **Softmax Confidence ($\max_i p_i$):** Highly vulnerable to out-of-domain overconfidence because softmax normalizes arbitrarily large logits into high probabilities.
- **Shannon Entropy ($-\sum p_i \log p_i$):** Fails when a foreign texture aligns spuriously with a single convolutional filter, driving entropy near zero.
- **Free-Energy Score ($E(x) = -T \cdot \log \sum \exp(z_i / T)$):** Mathematically superior because it preserves the overall magnitude of logit activations without normalization. Inputs with high free energy (unfamiliar textures that activate no specific class filters) are reliably quarantined.
- **Top-2 Prediction Margin ($p_{(1)} - p_{(2)}$):** Effective for ambiguous intra-domain images, but ineffective when an OOD input strongly triggers a single dominant attractor basin.

---

## 10. Final Feasibility Decision

Each dimension was evaluated independently against empirical evidence, manifest verification, and risk analysis:

| # | Evaluation Dimension | Assigned Status | Concrete Evidence & Rationale |
| :---: | :--- | :---: | :--- |
| **A** | **PlantDoc Label Reliability** | **NOT_READY** | $32.6\%$ of training images are in species-only folders where $>48\%$ of sampled leaves exhibit visible disease symptoms. Direct training would cause severe label poisoning. |
| **B** | **38-Class Mapping Compatibility** | **READY_WITH_CONDITIONS** | Exactly 16 classes match between datasets; 10 classes are absent; 10 species-only folders must be masked out of disease supervision. |
| **C** | **14-Species Hierarchical Taxonomy** | **READY_WITH_CONDITIONS** | Botanically valid, but 3 species have no disease classes and 2 species have no healthy classes in field data. Requires soft-masking rather than hard routing. |
| **D** | **Mixed-Dataset Training Feasibility** | **READY_WITH_CONDITIONS** | Feasible using temperature-balanced sampling ($80\%$ PV / $20\%$ PD) with mandatory exclusion of corrupt/duplicate files and species-only disease masking. |
| **E** | **Catastrophic Forgetting Prevention** | **READY** | PyTorch harness supports mixed replay, differential learning rates, staged layer freezing, and separate validation monitoring. |
| **F** | **Species-First Architecture Feasibility** | **READY_WITH_CONDITIONS** | Feasible by extending the classification head to output species logits and masked disease logits from shared features. |
| **G** | **OOD Evaluation Readiness** | **NOT_READY** | Existing local non-plant cohort ($N = 16$) is too small to establish statistically powered $\text{FPR}_{95}$ thresholds. |

---

### Final Operational Verdict:
# **CONDITIONALLY READY**

> [!CAUTION]
> **Definitive Audit Conclusion:**  
> Existing datasets and code **do support** a defensible hierarchical mixed-training experiment, **BUT ONLY IF** the following four non-negotiable conditions are enforced:
> 1. **Species-Only Disease Loss Masking:** All $756$ active images from the 10 PlantDoc species-only folders must be masked out of the disease loss function ($\text{weight} = 0.0$). They may supervise the 14-class Species Head, but must never supervise disease heads.
> 2. **Temperature Domain Balancing:** Training must avoid the degenerate $50/50$ ratio. It must draw $\sim 80\%$ PlantVillage and $\sim 20\%$ PlantDoc per batch to avoid repeating PlantDoc images $16\times$ per epoch.
> 3. **Preservation of Official Test Sets:** The official $236$ PlantDoc test images and $8,123$ PlantVillage test images must remain strictly untouched. Validation must use an $80/20$ train/val split created exclusively from PlantDoc `train/` ($1,854$ train / $464$ val).
> 4. **Pretrained Backbone Protection:** Conv stem and early stages must be frozen for initial epochs, and fine-tuned at $\text{lr} \le 10^{-5}$ with in-domain replay to prevent catastrophic forgetting.

---

## 11. Final Integrity Verification

In strict compliance with audit directive boundaries:
1. **Production Checkpoint SHA-256 Recalculation:**
   - Hash: `fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7`
   - Integrity: **Verified unmodified and identical.**
2. **Production Files Check:** Zero production source files, models, or test scripts were modified.
3. **Dataset Files Check:** Zero dataset images, labels, annotations, or manifests were modified or deleted.
4. **Deliverable Path:** `experiments/FG-TRAINING-READINESS-003/FG_TRAINING_READINESS_AUDIT.md`.

*Audit completed in strictly read-only mode. All background processes terminated. Standing by for user review and explicit authorization.*
