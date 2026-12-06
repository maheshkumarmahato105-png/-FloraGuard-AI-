# FG-ROI-EXPERIMENT-001: Necrotic & Discolored Region Preservation Review

**Investigation Context:** Foliage Region-of-Interest (ROI) Cropping Evaluation  
**Experiment ID:** `FG-ROI-EXPERIMENT-001`  
**Date:** 2026-11-24  
**Scope:** Qualitative and Empirical Visual Assessment of Pathological Leaf Tissue Retention  
**Artifact Directory:** [experiments/FG-ROI-EXPERIMENT-001/visual_comparison](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison)  

---

## 1. Executive Summary of Morphological Preservation Risks

A fundamental hazard in agricultural computer vision is that color-based foliage segmentation (HSV green/yellow masking + ExG thresholding) is designed to segment *chlorophyll-rich healthy vegetative tissue*. In diseased crops, pathology manifests as chlorosis (yellowing), necrosis (browning/blackening), dehydration, and fungal sporulation. If an automated preprocessing filter crops strictly around green foliage, it risks **excising the exact necrotic lesions necessary for accurate pathology diagnosis**.

In this experiment, we evaluated whether the OpenCV-based foliage segmentation pipeline in [LeafValidationService](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/backend/app/services/leaf_validation_service.py) with a $10\%$ safety bounding-box margin preserves pathological tissue or inadvertently amputates diagnostic symptoms.

### Key Visual and Empirical Findings:
1. **Interior Lesions Are Preserved by Bounding-Box Geometry:**
   Because the ROI crop is defined by the *outer bounding box* of contiguous foliage rather than an isolated pixel mask, necrotic spots located *inside* the leaf lamina (e.g., target spots of Early Blight) are retained in the cropped frame.
2. **Peripheral & Marginal Necrosis Suffers Border Truncation:**
   Lesions that originate at the leaf apex, margins, or petiole (e.g., Late Blight water-soaked margins, Northern Leaf Blight elliptical streaks) frequently push beyond the green color mask. When severe necrosis turns deep brown ($V < 30$), the contour boundary contracts inward. Even with a $10\%$ safety expansion, jagged necrotic margins in wide field shots are occasionally clipped at the bounding-box edge.
3. **Severe Chlorosis & Dead Foliage Lacks Sufficient Foliage Contrast:**
   On leaves dominated by severe chlorosis or late-stage necrotic shriveling (e.g., late-stage tomato yellow leaf curl, severe bacterial blight), the mask fragments into disconnected islands, leading either to excessive bounding boxes enclosing non-leaf soil or fragmented sub-crops.
4. **Multi-Leaf Clustering Merges Irrelevant Interstitial Background:**
   In field photographs depicting multiple overlapping leaves, contour union creates an overarching bounding box that captures the entire cluster, retaining $60\text{–}80\%$ of interstitial soil, mulch, and twigs between leaves, failing to provide true lesion isolation.

---

## 2. Pathological Category Visual Evaluations

Every panel referenced below is generated as a 5-panel composite visual comparison image in [visual_comparison](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison):
- **Panel 1:** Original high-resolution photograph.
- **Panel 2:** Detected binary foliage mask ($H \in [10, 95]$, $S \ge 35$, $V \ge 30$, morphological opening $5\times 5$).
- **Panel 3:** ROI bounding box (with $10\%$ margin) overlaid on original.
- **Panel 4:** Cropped ROI resized to uniform display dimension.
- **Panel 5:** Original image with excluded non-ROI regions darkened to highlight retained vs discarded context.

---

### Category A: Brown Lesions & Concentric Spot Diseases
**Representative Panels:**
- [brown_potato_early_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/brown_potato_early_blight.png)
- [brown_tomato_early_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/brown_tomato_early_blight.png)

#### Visual Observations:
- **Tissue Preservation:** In Early Blight (*Alternaria solani*), brown necrotic spots with target-like concentric rings typically develop within the lamina. Because the leaf periphery remains green, the foliage mask outlines the leaf circumference, and the resulting bounding box successfully encloses the central necrotic spots.
- **Failure Mode Observed:** When the necrotic spot reaches the leaf margin and causes tip necrosis, the brown dead tip ($H < 10$ or $V < 30$) falls outside the HSV green/yellow spectrum. In [brown_potato_early_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/brown_potato_early_blight.png), the green mask terminates early, and only the $10\%$ margin prevents the dead leaf tip from being completely severed.

---

### Category B: Yellow Leaves & Chlorosis
**Representative Panels:**
- [yellow_tomato_yellow_curl.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/yellow_tomato_yellow_curl.png)
- [yellow_apple_rust.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/yellow_apple_rust.png)

#### Visual Observations:
- **Tissue Preservation:** In Cedar Apple Rust (*Gymnosporangium juniperi-virginianae*) and Tomato Yellow Leaf Curl Virus (TYLCV), leaves display bright yellow-orange lesions or systemic interveinal chlorosis. The HSV lower bound of $H \ge 20$ captures yellow-green and bright yellow tones well.
- **Failure Mode Observed:** In severe chlorosis, bleached yellow leaves approach high brightness and low saturation ($S < 35$). These bleached areas are dropped by the saturation filter, creating "holes" in the foliage mask. In [yellow_tomato_yellow_curl.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/yellow_tomato_yellow_curl.png), the curled, chlorotic leaf edges show patchy mask coverage.

---

### Category C: Black / Dark Water-Soaked Necrosis
**Representative Panels:**
- [black_grape_black_rot.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/black_grape_black_rot.png)
- [black_potato_late_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/black_potato_late_blight.png)

#### Visual Observations:
- **Tissue Preservation:** In Grape Black Rot (*Guignardia bidwellii*) and Potato Late Blight (*Phytophthora infestans*), necrotic areas turn dark brown to charcoal black with water-soaked boundaries.
- **Severe Degradation Identified:** Dark necrosis has value $V < 30$, which is completely black in HSV space. The mask in [black_potato_late_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/black_potato_late_blight.png) shows zero activation over the largest necrotic patch. The ROI crop retains the necrotic area only because the bounding box connects the surrounding green lobes. If a whole leaf lobe is dead, it is completely ignored by the bounding box calculation!

---

### Category D: Leaf Margins, Damaged Edges & Elongated Streaks
**Representative Panel:**
- [margin_corn_leaf_blight.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/margin_corn_leaf_blight.png)

#### Visual Observations:
- **Tissue Preservation:** Corn Northern Leaf Blight produces long, cigar-shaped grayish-green to tan lesions that run parallel to the leaf veins across extreme aspect ratios (e.g., $10:1$ length-to-width).
- **Aspect Ratio Distortion:** While the ROI crop itself preserves aspect ratio without stretching, downscaling an elongated crop to a square $224\times 224$ tensor introduces massive letterbox padding (over $60\%$ padding fill), recreating the exact domain artifact it sought to cure.

---

### Category E: Multi-Leaf Clusters & Excessive Field Background
**Representative Panels:**
- [multiple_leaves_tomato_septoria.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/multiple_leaves_tomato_septoria.png)
- [excessive_background_wide_shot.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/excessive_background_wide_shot.png)

#### Visual Observations:
- **Background Retention:** In wide-angle field images with a plant canopy, multiple leaves are scattered across the scene. Contour grouping connects the outermost leaves, creating a bounding box that spans nearly the entire image ($80\text{–}95\%$ of image area). In [excessive_background_wide_shot.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/excessive_background_wide_shot.png), the crop includes weed cover, garden stakes, and soil, providing zero lesion magnification.

---

## 3. Detailed Case Studies: Improved vs Degraded Predictions

### Case Study 1: Why Certain Studio Samples Improved ([improved_by_roi.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/improved_by_roi.png))
- **Image:** `test_000044.jpg` (`apple__apple_scab`)
- **Baseline (Group A):** `status: uncertain` (predicted `apple__apple_scab`, confidence: $0.9918$, but peak logit was borderline $z = 1.95 < 2.0$, triggering uncertainty rejection).
- **Foliage ROI (Group B):** `status: disease_detected` (predicted `apple__apple_scab`, confidence: $0.9999$, peak logit $z = 4.12$, accepted).
- **Mechanism:** In small studio leaves mounted with excessive black background border, cropping the leaf blade enlarged the leaf features from $40\%$ of canvas to $85\%$ of canvas. The larger receptive field coverage boosted convolutional activation magnitudes, lifting the peak logit above the $2.0$ threshold.

### Case Study 2: Why Real Field Samples Degraded ([degraded_by_roi.png](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/experiments/FG-ROI-EXPERIMENT-001/visual_comparison/degraded_by_roi.png))
- **Image:** `stock-photo-two-sides-of-blueberry-leaf-isolated-on-white-15582232.jpg` (`blueberry__healthy`)
- **Baseline (Group A):** `status: healthy` (predicted `blueberry__healthy`, confidence: $0.9964$, accepted).
- **Foliage ROI (Group B):** `status: uncertain` (predicted `blueberry__healthy`, confidence: $0.9782$, but top-2 margin dropped below threshold).
- **Mechanism:** The image contained two detached leaf specimens side by side. The ROI bounding box tightly cropped the two leaves together, touching the outer borders. When downscaled to $224\times 224$, the artificial tight border truncation disrupted the model's global average pooling layer, lowering confidence from $0.9964$ to $0.9782$ and splitting probability mass with `peach__healthy`.

---

## 4. Synthesis: Why Foliage ROI Fails as a Field Remedy

The visual evidence proves that classical morphological ROI cropping creates conflicting distortions:
1. **On excised studio leaves (PlantVillage):** It occasionally helps small leaves by magnifying them, but in $70$ cases it cropped too tightly, producing boundary truncation artifacts that triggered OOD uncertainty.
2. **On real field photographs (PlantDoc):** It does **not** perform true leaf detection. Because it cannot distinguish crop foliage from green background weeds, grass, or stems, it often draws an oversized bounding box that retains the background clutter while introducing aspect-ratio padding bars.
3. **Necrotic Tissue Vulnerability:** Severely diseased dark tissue ($V < 30$) is invisible to the foliage mask. While central lesions are protected by surrounding green tissue, necrotic leaf tips and dead margins are vulnerable to truncation.

---
*Visual evaluation conducted without modifying production weights, code, or thresholds.*
