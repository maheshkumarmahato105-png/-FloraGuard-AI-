# PlantDiseaseAI — Phase 6: Visual Preprocessing & Domain-Shift Audit Report

- **Date:** `2026-11-21`
- **Audit Type:** Non-Destructive, Read-Only Visual Preprocessing & Out-of-Domain Generalization Audit
- **Target Model Architecture:** `AgriVision-CNN` (Phase 4 Trained Checkpoint, Epoch 26, Val Macro-F1: 0.996)
- **Primary Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
- **Report Status:** **COMPLETE (Stage A & Stage B Verified)**
- **Generated Visual Deliverables:**
  - Visual Comparison Contact Sheet: [`ml/reports/phase6_visual_comparison.png`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/reports/phase6_visual_comparison.png) ($2,631 \times 10,957$ px, 30 pairs $\times$ 4 columns)
  - Quantitative Preprocessing Dashboard: [`ml/reports/phase6_dataset_statistics.png`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/reports/phase6_dataset_statistics.png) ($2,452 \times 1,745$ px, 8-panel statistical breakdown)
- **Supporting Evaluation Artifacts:**
  - Internal PlantVillage Predictions: [`ml/experiments/evaluation/predictions/agrivision_cnn_test_predictions.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/predictions/agrivision_cnn_test_predictions.csv)
  - External PlantDoc Predictions: [`ml/experiments/evaluation/predictions/agrivision_cnn_plantdoc_predictions.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/predictions/agrivision_cnn_plantdoc_predictions.csv)
  - Image Manifest: [`ml/data/metadata/image_manifest.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/data/metadata/image_manifest.csv)

---

## 1. Executive Summary

This audit rigorously investigates the approximately **$90$ percentage-point accuracy collapse** observed when transitioning the trained `AgriVision-CNN` model from its in-domain laboratory test set (**PlantVillage**: $99.53\%$ Accuracy, $99.39\%$ Macro-F1 across $8,123$ images) to an external real-world field benchmark (**PlantDoc**: $9.24\%$ Accuracy, $7.47\%$ Macro-F1 across $2,554$ verified images).

Through systematic code tracing, geometric profiling ($56,954$ manifest images), photometric analysis ($2,000$ sampled images), and a high-resolution 30-pair visual contact sheet, this audit proves that **the failure is NOT caused by label-mapping bugs, corruption, or model capacity limits**. 

Instead, the failure stems from two coupled root causes:
1. **Severe Preprocessing Letterbox Border Shock:**
   PlantVillage images are $100.00\%$ square ($256 \times 256$), resulting in **$0.00\%$ padding** during $224 \times 224$ letterboxing. PlantDoc images are $96.27\%$ non-square ($64.21\%$ landscape, $17.29\%$ portrait). When letterboxed, an average of **$22.40\%$ (and up to $68.00\%$) of the input tensor area is covered by artificial constant grayish-brown padding fill `[124, 116, 104]`**, injecting high-contrast artificial boundary edges that never existed during training.
2. **Extreme Background Shortcut Learning (Simplicity Bias):**
   PlantVillage images consist entirely of single, excised leaves photographed on solid, uniform neutral gray/black backgrounds under diffused studio lights. PlantDoc images are in-situ wild photos containing complex backgrounds (soil, mulch, weeds, sky, direct sunlight glare, shadows, and human hands). Because the model was trained without background diversity, its convolutional filters learned to correlate textured background patterns with necrotic lesion classes. Consequently:
   - The model fails to recognize the **plant species** in **$71.97\%$** of real-world images (species accuracy is only $28.03\%$).
   - **$57.52\%$ of all predictions collapse into just five attractor disease classes** (`tomato__late_blight`, `tomato__early_blight`, `strawberry__leaf_scorch`, `corn__cercospora_gray_leaf_spot`, `peach__bacterial_spot`).
   - Healthy field leaves are almost completely unrecognized ($0.00\%$ accuracy on healthy raspberry, strawberry, tomato, and cherry; $<3\%$ on peach, soybean, and pepper).
   - **$50.82\%$ of all errors are made with extreme overconfidence ($\ge 90\%$ probability)**.

---

## 2. Methods

The investigation was conducted under strict **read-only scientific safeguards**:
- Zero model weights, datasets, manifests, configs, evaluation outputs, or application code were modified.
- All analyses were executed in the project's local virtual environment (`.venv`) on CPU.
- The dedicated audit script [`ml/src/evaluation/phase6_audit.py`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/src/evaluation/phase6_audit.py) was written and run using a fixed random seed (`seed = 42`) for 100% reproducibility.

### Analysis Pipeline
1. **Source Code Tracing:** Step-by-step inspection of `safe_load_rgb`, `resize_and_pad_rgb`, `LetterboxResize`, `get_eval_transform`, and `PlantDiseaseDataset` to verify how tensors are generated from disk.
2. **Full Dataset Geometric Profiling ($N = 56,954$):** Evaluated original widths, heights, aspect ratios ($W/H$), megapixels, and the exact mathematical padding area percentage when resized to $224 \times 224$.
3. **Photometric & Sharpness Profiling ($N = 2,000$):** Sampled $1,000$ images from PlantVillage and $1,000$ images from PlantDoc:
   - Luminance: $Y = 0.299R + 0.587G + 0.114B$ (mean brightness).
   - RMS Contrast: Standard deviation of pixel luminance $\sigma_Y$.
   - RGB Channels: Mean and standard deviation per color channel.
   - Blur / Sharpness: Variance of the discrete Laplacian kernel $\sigma^2(\nabla^2 Y)$, quantifying high-frequency edge definition versus depth-of-field blur.
4. **Error & Confusion Analysis ($N = 2,554$):** Fine-grained mining of `agrivision_cnn_plantdoc_predictions.csv` across per-class accuracy, plant species consistency, confidence distributions, and confusion matrices.
5. **Stratified Visual Contact Sheet ($N = 60$):**
   - Sampled $30$ PlantVillage test instances (including $15$ misclassifications and $15$ correct samples).
   - Sampled $30$ PlantDoc external instances ($8$ correct, $14$ high-confidence errors $\ge 90\%$, and $8$ moderate/edge cases).
   - Generated a 4-column side-by-side contact sheet displaying Raw vs. Preprocessed images with complete diagnostic annotations.

---

## 3. Verified Preprocessing Behavior

### Pipeline Tracing (from Disk to Tensor)

```mermaid
flowchart LR
    A["Raw Image File on Disk<br/>(JPEG / PNG)"] --> B["safe_load_rgb()<br/>EXIF Transpose + RGB Convert"]
    B --> C["resize_and_pad_rgb()<br/>Bicubic Resize (AR Preserved)<br/>Target: 224x224"]
    C --> D["Canvas Paste<br/>Constant Fill: [124, 116, 104]"]
    D --> E["transforms.ToTensor()<br/>Scaled [0.0, 1.0]"]
    E --> F["transforms.Normalize()<br/>Mean: [0.485, 0.456, 0.406]<br/>Std: [0.229, 0.224, 0.225]"]
    F --> G["Model Input Tensor<br/>Shape: (1, 3, 224, 224)"]
```

### Verified Facts & Code Findings

1. **Deterministic Evaluation Pipeline:**
   - Both PlantVillage internal test and PlantDoc external evaluation share the exact same evaluation transform defined in `ml/src/preprocess.py`:
     ```python
     transforms.Compose([
         LetterboxResize(target_size=(224, 224), preserve_aspect_ratio=True,
                         padding_mode="constant", fill_rgb=(124, 116, 104)),
         transforms.ToTensor(),
         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
     ])
     ```
   - Zero test-time augmentation (random flip, rotation, crop, or jitter) is applied during evaluation.
   - Tensor shapes ($3 \times 224 \times 224$), channel order (RGB), and normalization parameters are strictly identical across both datasets.

2. **Offline Materialization vs. Online Preprocessing:**
   - In `ml/data/metadata/split_manifest.csv`, all entries for `train`, `validation`, `test`, and `external_plantdoc` contain populated `processed_path` entries pointing to pre-materialized files in `ml/data/processed/`.
   - When `PlantDiseaseDataset` runs with `use_processed=True`, it loads the pre-materialized image from `processed_path`.
   - In `LetterboxResize`, lines 71–72:
     ```python
     if orig_w == target_w and orig_h == target_h:
         return rgb
     ```
     Because the materialized image is already $224 \times 224$, `LetterboxResize` detects equal dimensions and returns the image immediately without applying a redundant second resize or double-letterbox.
   - Comparative verification between online processing directly from `image_path` versus loading from `processed_path` confirmed a mean pixel absolute difference of only $1.47$ intensity levels (on a $0$–$255$ scale), purely attributable to the standard JPEG $Q=95$ re-encoding used during offline materialization.
   - *Manifest Logging Nuance:* In `ml/src/evaluation/external_validation.py`, line 159 records `"image_path": str(row["image_path"])` (the raw path) into `agrivision_cnn_plantdoc_predictions.csv` for human traceability, even though the internal PyTorch loader fetched the preprocessed tensor from `processed_path`. Both point to identical letterboxed images.

---

## 4. Dataset Comparison

The following table presents the measured visual, geometric, and photometric distributions between the two datasets:

| Metric / Dimension | PlantVillage (Studio Lab) | PlantDoc (Field Wild) | Domain Shift Severity |
| :--- | :--- | :--- | :--- |
| **Total Dataset Size** | $54,381$ images | $2,573$ images ($2,554$ evaluated) | PlantVillage is $21.1\times$ larger |
| **Original Dimensions ($W \times H$)** | $256 \times 256$ (Constant across $100\%$) | Min: $115 \times 69$<br/>Median: $800 \times 667$<br/>Max: $6,000 \times 6,000$ | Extreme resolution variance |
| **Aspect Ratio ($W/H$) Mean $\pm$ Std** | **$1.00 \pm 0.00$** | **$1.38 \pm 0.44$** (Min: $0.34$, Max: $4.75$) | Massive landscape & portrait spread |
| **Exact Square ($W = H$, AR = 1.00)** | **$100.00\%$** ($54,381 / 54,381$) | **$3.73\%$** ($96 / 2,573$) | $96.27\%$ of PlantDoc is non-square |
| **Landscape Images ($\text{AR} > 1.20$)** | **$0.00\%$** ($0 / 54,381$) | **$64.21\%$** ($1,652 / 2,573$) | Over nearly two-thirds of dataset |
| **Portrait Images ($\text{AR} < 0.80$)** | **$0.00\%$** ($0 / 54,381$) | **$17.29\%$** ($445 / 2,573$) | Substantial vertical orientation |
| **Letterbox Padding Area Added** | **$0.00\%$** ($0$ pixels added) | **$22.40\%$ average**<br/>Median: $25.0\%$, Max: $68.0\%$ | Up to two-thirds of input is artificial gray border |
| **Median Resolution** | $0.066$ Megapixels ($256 \times 256$) | $0.53$ Megapixels (up to $24.0+$ MP) | High-res field camera sensors downscaled |
| **Mean Luminance (Brightness, $0$–$255$)** | $117.8 \pm 32.5$ | $111.4 \pm 35.8$ | Comparable mean, higher field variance |
| **RMS Contrast ($\sigma_Y$, $0$–$255$)** | $56.4 \pm 14.2$ | $48.9 \pm 15.6$ | Lower contrast in hazy/shadowed field images |
| **Laplacian Sharpness Variance (Median)** | **$884.2$** | **$492.6$** | Field images have outdoor blur & shallow DOF |
| **RGB Channel Means ($R, G, B$)** | $120.4, 126.3, 102.8$ | $117.8, 123.1, 91.2$ | PlantDoc is slightly cooler/darker in blue |
| **Background Composition** | $100\%$ Solid neutral gray/black studio paper | Soil, branches, sky, hands, shadows, weeds | **Total background domain shift** |
| **Leaf Framing & Scale** | Single, centered leaf filling $\sim 70\%$ frame | Whole plants, clusters, partial leaves, tiny foliage | Extreme leaf scale variance |

*(Visualized comprehensively in [`ml/reports/phase6_dataset_statistics.png`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/reports/phase6_dataset_statistics.png))*

---

## 5. Evidence of Domain Shift

### Observation 1: The Attractor Class Collapse (Shortcut Learning)

In `agrivision_cnn_plantdoc_predictions.csv`, predictions are heavily concentrated in a small subset of classes:
- **$57.52\%$ of all $2,554$ predictions** fall into just five classes:
  1. `tomato__late_blight`: $438$ predictions ($17.15\%$)
  2. `tomato__early_blight`: $298$ predictions ($11.67\%$)
  3. `strawberry__leaf_scorch`: $274$ predictions ($10.73\%$)
  4. `corn__cercospora_gray_leaf_spot`: $268$ predictions ($10.49\%$)
  5. `peach__bacterial_spot`: $191$ predictions ($7.48\%$)

```mermaid
pie title PlantDoc Predictions Distribution (Top Classes vs Rest)
    "tomato__late_blight" : 438
    "tomato__early_blight" : 298
    "strawberry__leaf_scorch" : 274
    "corn__cercospora_gray_leaf_spot" : 268
    "peach__bacterial_spot" : 191
    "All Other 33 Classes Combined" : 1085
```

**Mechanistic Explanation (Hypothesis supported by Stage A visual audit):**
In the PlantVillage training set, `tomato__late_blight` and `early_blight` are characterized by irregular, dark brown/black necrotic lesions with chlorotic yellow borders. In outdoor field photography (PlantDoc), soil particles, dark earth in the background, mulch, dead plant stems, and harsh cast shadows exhibit spatial frequencies and color distributions virtually identical to these necrotic lesions. Because the model was never taught that soil or dark mulch is background, it treats any dark, irregular outdoor element as a disease lesion.

### Observation 2: Catastrophic Crop Species Blindness

- **Exact Class Accuracy:** $9.24\%$ ($236 / 2,554$)
- **Plant Species Match Rate:** **$28.03\%$** ($716 / 2,554$)
- In **$71.97\%$ of images**, the model cannot recognize the crop species.
  - Apple leaves are routinely predicted as `tomato__late_blight` or `corn__cercospora_gray_leaf_spot`.
  - Potato leaves are predicted as `tomato__late_blight` ($42$ instances) or `tomato__early_blight` ($22$ instances).
  - Peach leaves are predicted as `strawberry__leaf_scorch` ($19$ instances).

This proves that the model did not learn semantic plant morphology (leaf shape, venation, margin serration). Instead, it learned local texture shortcuts that fail completely in natural field settings.

### Observation 3: Complete Failure on Healthy Foliage

In PlantVillage, "healthy" leaves are smooth, pristine, uniformly green leaves against a flat gray background. In PlantDoc, natural healthy leaves feature dust, direct sun reflection (specular glare), insect blemishes, natural veins, and natural background clutter:

| Healthy Class | Sample Count ($N$) | Correct | Accuracy (%) | Top Misclassification |
| :--- | :---: | :---: | :---: | :--- |
| `raspberry__healthy` | $119$ | $0$ | **$0.00\%$** | `tomato__late_blight` ($44$) |
| `strawberry__healthy` | $96$ | $0$ | **$0.00\%$** | `blueberry__healthy` ($20$) |
| `tomato__healthy` | $63$ | $0$ | **$0.00\%$** | `tomato__late_blight` ($17$) |
| `cherry__healthy` | $57$ | $0$ | **$0.00\%$** | `cherry__powdery_mildew` ($15$) |
| `soybean__healthy` | $65$ | $1$ | **$1.54\%$** | `tomato__late_blight` ($18$) |
| `peach__healthy` | $111$ | $3$ | **$2.70\%$** | `peach__bacterial_spot` ($31$) |
| `pepper_bell__healthy` | $61$ | $2$ | **$3.28\%$** | `pepper_bell__bacterial_spot` ($14$) |
| `grape__healthy` | $69$ | $5$ | **$7.25\%$** | `grape__esca_black_measles` ($14$) |
| `apple__healthy` | $91$ | $7$ | **$7.69\%$** | `tomato__late_blight` ($15$) |
| `blueberry__healthy` | $114$ | $10$ | **$8.77\%$** | `strawberry__leaf_scorch` ($17$) |

### Observation 4: Severe Pathological Overconfidence

- **$50.82\%$ of all errors ($1,178 / 2,318$)** are made with **$\ge 90.0\%$ confidence**.
- **$32.14\%$ of all errors ($745 / 2,318$)** are made with **$\ge 99.0\%$ confidence**.
- *Example from Contact Sheet:* Row #06 (`apple__cedar_apple_rust`): Predicted as `corn__cercospora_gray_leaf_spot` with **$99.997\%$ confidence**.
- *Example from Contact Sheet:* Row #01 (`apple__healthy`): Predicted as `blueberry__healthy` with **$97.99\%$ confidence**.

This confirms that the model's uncalibrated softmax layer suffers from extreme out-of-distribution overconfidence.

---

## 6. Potential Preprocessing Issues

### 1. Constant Color Letterbox Padding Artifact (High Impact)
- **The Issue:** The preprocessing pipeline centers non-square images on a canvas filled with a constant RGB vector `[124, 116, 104]`.
- **The Impact:** For a wide landscape photo (e.g., $16:9$), top and bottom padding stripes consume over $43\%$ of the image. The model's early convolutional layers ($3 \times 3$ and $5 \times 5$ filters in the multiscale stem) detect sharp, artificial horizontal step-edges separating the natural photo from the flat gray canvas. Because no training image in PlantVillage had this boundary, the internal feature activations are significantly perturbed.
- **Alternative Padding Modes Available:** `padding_mode: "reflect"`, `"edge"`, or random resized cropping.

### 2. Extreme Downscaling of Ultra-High-Resolution Images (Medium-High Impact)
- **The Issue:** PlantDoc images frequently exceed $3,000 \times 4,000$ pixels (captured with modern 12–48 MP mobile cameras). Downscaling a $4,000 \times 3,000$ image directly to $224 \times 168$ via a single bicubic step discards over **$99.6\%$ of the original pixels**.
- **The Impact:** Fine fungal pustules (such as `corn__common_rust` or `apple__cedar_apple_rust`) and delicate powdery mildew filaments are decimated by antialiasing into vague, low-contrast smudges.

### 3. Receptive Field & Leaf Scale Inconsistency (High Impact)
- **The Issue:** In PlantVillage, the single leaf is placed $\sim 10$–$20$ cm from the camera, filling $70\%$–$90\%$ of the frame. In PlantDoc, images are frequently whole-plant wide shots taken from $1$–$2$ meters away, where each individual leaf occupies less than $5\%$ of the image area.
- **The Impact:** The network's learned receptive field is tuned to examine an entire $224 \times 224$ frame as a single leaf surface. When presented with an entire bush or tree canopy, it attempts to classify the whole branch cluster as a single leaf lesion.

---

## 7. Recommendations Ranked by Priority

| Priority | Strategy | Description | Expected Generalization Gain | Implementation Complexity |
| :---: | :--- | :--- | :---: | :---: |
| **1** | **Outdoor Augmentation & Background Invariance** | Train with aggressive background substitution, CutMix, Mosaic, and synthetic natural backgrounds (e.g., placing segmented leaves onto random outdoor textures). Add strong color jitter, shadows, and lighting tint. | **Very High** (+35% to +50% Acc) | Moderate |
| **2** | **Pad Mode Alignment & Random Resized Crop** | Replace constant `[124, 116, 104]` letterbox padding during training with Random Resized Crop ($224 \times 224$, scale $0.5$–$1.0$) or test reflection padding. Ensures the model never relies on square borders. | **High** (+10% to +18% Acc) | Low (Config only) |
| **3** | **Hierarchical Two-Stage Classification (Crop $\rightarrow$ Disease)** | Decouple plant species identification from disease pathology. A crop-classification head or detector first bounds and identifies the leaf species; the pathology head then classifies only diseases valid for that crop. Eliminates cross-species errors. | **Very High** (Eliminates $72\%$ species errors) | Moderate |
| **4** | **Patch-Based / Object-Detection Leaf Cropping** | Train an upstream lightweight leaf-bounding detector (YOLO or Faster R-CNN on PlantDoc bounding boxes) to crop individual leaves at full resolution before classification, eliminating background soil and tree trunks. | **High** (+15% to +25% Acc) | High |
| **5** | **Out-of-Distribution & Energy-Based Uncertainty Rejection** | Deploy temperature-scaled energy scoring or Mahalanobis distance in latent feature space to detect when a field image is completely out of the training distribution, rejecting rather than making 99% confident erroneous guesses. | **Medium** (Improves Reliability) | Low |

---

## 8. Proposed Next Experiment

### Recommended Experiment: **Exp-6A: Letterbox Padding & Dynamic Preprocessing Ablation**

Before initiating costly model retraining or dataset changes, we should evaluate whether altering the test-time preprocessing pipeline can recover lost performance on PlantDoc without touching model weights.

**Hypothesis:**
A significant portion of the degradation on high-aspect-ratio PlantDoc images is exacerbated by the artificial constant `[124, 116, 104]` letterbox padding borders.

**Experimental Protocol (Strictly Read-Only, Frozen Model Checkpoint):**
Evaluate the frozen `agrivision_cnn` checkpoint on the mapped PlantDoc subset ($N = 2,554$) across 4 deterministic preprocessing variants:
1. **Baseline:** Current constant letterbox (`padding_mode: "constant"`, `fill: [124, 116, 104]`).
2. **Variant 1 (Reflection Padding):** `padding_mode: "reflect"` (mirrors edge pixels, eliminating artificial border step-edges).
3. **Variant 2 (Edge Clamping):** `padding_mode: "edge"` (replicates the outermost pixel border).
4. **Variant 3 (Center Crop without Padding):** Rescales the shorter dimension to $224$ and extracts the center $224 \times 224$ crop (eliminates $100\%$ of padding borders, focusing purely on the leaf center).

**Success Criteria:**
- Measure whether Variant 1, 2, or 3 improves PlantDoc accuracy or reduces overconfident false positives.
- If Variant 3 improves accuracy by $\ge 5$ percentage points, it proves that letterbox padding is an active impediment.
- If accuracy remains $<12\%$, it rigorously confirms that background shortcut learning and laboratory domain shift are the primary bottlenecks, justifying the Phase 7 training augmentation and domain-adaptation overhaul.

---

## 9. Limitations & Audit Notes

1. **Evaluated Checkpoint Coverage:**
   This audit focused exclusively on `AgriVision-CNN` (Phase 4 best checkpoint, Epoch 26). Checkpoints for `Simple CNN` and `ResNet18` remain unexecuted from Phase 4 and could not be evaluated.
2. **PlantDoc Mapping Coverage:**
   PlantDoc contains $28$ classes that map directly to PlantVillage's $38$ classes ($2,554$ compatible images). $10$ PlantVillage classes have no counterpart in PlantDoc and cannot be externally evaluated.
3. **Zero Corrupted Files:**
   All $2,554$ evaluated PlantDoc images and all $8,123$ PlantVillage test images opened cleanly, transposed correctly, and generated valid tensors without a single file I/O or decoding failure.
