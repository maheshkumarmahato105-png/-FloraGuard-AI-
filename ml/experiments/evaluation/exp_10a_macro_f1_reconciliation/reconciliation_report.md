# Exp-10A Targeted Metric Reconciliation Audit Report
## Discrepancy Investigation: C13_raw_standard_control Macro F1 Scaling

- **Project:** Plant Disease Detection / FloraGuard AI
- **Experiment ID:** `exp_10a_macro_f1_reconciliation`
- **Audit Target:** Condition `C13_raw_standard_control` vs `C01_baseline_historical`
- **Evaluated Dataset:** PlantDoc External Evaluation Benchmark ($N = 2,554$ mapped images)
- **Model Checkpoint:** `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` (Frozen AgriVision-CNN, 38 canonical classes)
- **Audit Type:** Deterministic read-only mathematical verification
- **Execution Mode:** CPU-only, zero GPU work, zero model inference, zero checkpoint alterations

---

## 1. Executive Summary & Root Cause Resolution

### The Question Under Investigation
In the Exp-10A results review, an apparent scaling discrepancy was observed for condition `C13_raw_standard_control`:
- Reported 28-class macro F1 = 6.979%
- Reported "38-class" macro F1 = 5.281%

Under the assumption that the 10 absent classes have F1 = 0 and the 28 present class F1 scores are identical, the expected scaling formula yields:
$$6.978639\% \times \frac{28}{38} = 5.142155\% \approx 5.142\% \neq 5.281\%$$

Conversely, for condition `C01_baseline_historical`, the reported 28-class macro F1 (7.465%) scaled to the 38-class macro F1 (5.501%) with exact agreement:
$$7.465279\% \times \frac{28}{38} = 5.500732\% \approx 5.501\%$$

### The Exact Mathematical Root Cause
The discrepancy is **NOT** a calculation error, rounding defect, or corrupted prediction file. It is the exact mathematical consequence of a subtle, documented default behavior in scikit-learn's metric calculation:

1. **Default `labels=None` in scikit-learn:**
   In `sklearn.metrics.precision_recall_fscore_support` and `f1_score`, when `labels=None` (the default), scikit-learn dynamically sets `labels` to the sorted unique union of classes present in either ground truth or predictions:
   $$\mathcal{L}_{\text{eval}} = \text{unique}(y_{\text{true}} \cup y_{\text{pred}})$$ 
   The macro average is then divided by $K = |\mathcal{L}_{\text{eval}}|$, NOT the 38 canonical classes of the model.

2. **Ground Truth Composition ($N = 2,554$):**
   PlantDoc contains samples from **28 present canonical classes**. Exactly **10 canonical classes** have zero ground-truth support.

3. **Condition C01 Behavior ($K = 38$):**
   Under historical baseline `C01_baseline_historical`, the model emitted false-positive predictions for **all 10 absent classes** (including exactly 1 prediction for `potato__healthy` on sample `img_1823`).
   $$\mathcal{L}_{\text{eval, C01}} = 28 \text{ present} + 10 \text{ absent} = 38 \implies K = 38$$
   $$\text{Macro F1}_{\text{C01}} = \frac{2.090278151910}{38} = 5.500732\% \quad \left(7.465279\% \times \frac{28}{38} = 5.500732\%\right)$$
   Here, $K = 38$, so scikit-learn's dynamic union denominator happened to equal the 38 canonical classes.

4. **Condition C13 Behavior ($K = 37$):**
   Under matched raw control `C13_raw_standard_control`, the model predicted false positives for 9 of the absent classes, but **emitted exactly 0 predictions for `potato__healthy`** (sample `img_1823` shifted prediction from `potato__healthy` to `grape__esca_black_measles`).
   Because `potato__healthy` had **0 ground-truth samples** and **0 predicted samples**, scikit-learn completely omitted it from the macro average:
   $$\mathcal{L}_{\text{eval, C13}} = 28 \text{ present} + 9 \text{ absent} = 37 \implies K = 37$$
   $$\text{Macro F1}_{\text{C13 (sklearn default)}} = \frac{1.954019005832}{37} = 5.281132448196\% \approx 5.2811\%$$
   $$\mathbf{6.978639306544\% \times \frac{28}{37} = 5.281132448196\% \equiv 5.281\%!}$$

The mathematical match is exact to full double-precision floating-point accuracy ($< 10^{-15}$).

---

## 2. Reconciliation Matrix & Precision Breakdown

| Metric / Parameter | C01 Historical Baseline | C13 Matched Raw Control | Mathematical Relationship / Formula |
|:---|:---:|:---:|:---|
| **Evaluated Images ($N$)** | 2,554 | 2,554 | Paired evaluation set |
| **Correct Predictions** | 236 | 219 | Exact count |
| **Accuracy** | 9.2404% | 8.5748% | $\text{Correct} / 2554$ |
| **Sum of $F_1$ over 28 Present Classes** | **2.090278151910** | **1.954019005832** | $\sum_{i=1}^{28} F_1(c_i)$ |
| **Sum of $F_1$ over 10 Absent Classes** | **0.000000000000** | **0.000000000000** | Strictly zero (Support = 0, TP = 0) |
| **Sum of $F_1$ over all 38 Classes** | **2.090278151910** | **1.954019005832** | Identical to 28-class sum |
| **Present Classes ($N_{\text{pres}}$)** | 28 | 28 | Classes with support $> 0$ |
| **Absent Classes Predicted ($N_{\text{abs, pred}}$)** | 10 | 9 | Absent classes with $\ge 1$ prediction |
| **Scikit-learn Union Size ($K$)** | **38** | **37** | $|\text{unique}(y_{\text{true}} \cup y_{\text{pred}})|$ |
| **Omitted Canonical Class** | *None* | `potato__healthy` | 0 support, 0 predictions |
| **Macro $F_1$ (28 Present Classes)** | **7.465279%** | **6.978639%** | $\sum F_1 / 28$ |
| **Macro $F_1$ (Scikit-Learn Default $K$)** | **5.500732%** | **5.281132%** | $\sum F_1 / K$ (Reported in Exp-10/10A) |
| **Macro $F_1$ (True 38 Canonical Classes)** | **5.500732%** | **5.142155%** | $\sum F_1 / 38$ (Fixed canonical denominator) |
| **Scaling Formula $\times (28/38)$** | **5.500732%** | **5.142155%** | $F_{1,\text{macro, 28}} \times (28/38)$ |
| **Scaling Formula $\times (28/37)$** | **5.649397%** | **5.281132%** | $F_{1,\text{macro, 28}} \times (28/37)$ |
| **Discrepancy (Sklearn Default vs True 38)** | **+0.000000%** | **+0.138977%** | Arising from $K=37$ vs $K=38$ |

---

## 3. Systematic Findings on All 10 User Tasks

### Task 1: Extract exact per-class $F_1$ values for C13
All 38 canonical class metrics were extracted with full float64 precision and written to [`exact_class_f1_values.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_10a_macro_f1_reconciliation/exact_class_f1_values.csv).
- 19 classes have $F_1 > 0$ (highest: `tomato__leaf_mold` at 0.470588).
- 9 present classes have $F_1 = 0$ due to 0 true positives.
- All 10 absent classes have $F_1 = 0.000000000000$.

### Task 2: Verify the number of classes included in each macro average
- 28-class macro F1 includes strictly the 28 ground-truth present classes (denominator = 28).
- Exp-10 / Exp-10A reported macro F1 for C13 included **37 classes** (denominator = 37).
- True canonical macro F1 over all model output classes includes **38 classes** (denominator = 38).

### Task 3: Verify class lists match across definitions
The canonical 38-class list from checkpoint `best_model.pth` is identical to `training_config` and `split_manifest`.
- PlantDoc ground truth contains 28 classes.
- The 10 absent classes are: `apple__black_rot`, `cherry__powdery_mildew`, `corn__healthy`, `grape__esca_black_measles`, `grape__leaf_blight_isariopsis`, `orange__huanglongbing_citrus_greening`, `peach__bacterial_spot`, `potato__healthy`, `strawberry__leaf_scorch`, `tomato__target_spot`.
- In C13, 9 of these 10 absent classes received false positive predictions. Exactly 1 class (`potato__healthy`) received 0 predictions.

### Task 4: Check zero-support and undefined metric handling
Scikit-learn uses `zero_division=0`:
- When support = 0 and predictions = 0 (`potato__healthy` in C13): precision = 0/0 = 0.0, recall = 0/0 = 0.0, F1 = 0.0.
- When support = 0 and predictions > 0 (e.g., `peach__bacterial_spot` with 200 false positives): precision = 0/200 = 0.0, recall = 0/0 = 0.0, F1 = 0.0.
Thus, all 10 absent classes have F1 identically equal to zero.

### Task 5: Independently calculate macro F1 over 28 and 38 classes
Using exact unrounded float values:
$$\sum_{c=1}^{28} F_1(c) = 1.9540190058320478$$
- Macro F1 over 28 present classes: $1.9540190058320478 / 28 = 0.06978639306543028 \implies \mathbf{6.9786\%}$
- Macro F1 over 37 union classes: $1.9540190058320478 / 37 = 0.05281132448194724 \implies \mathbf{5.2811\%}$
- Macro F1 over 38 canonical classes: $1.9540190058320478 / 38 = 0.05142155278505389 \implies \mathbf{5.1422\%}$

### Task 6: Verify whether absent classes have F1=0
Verified: $\forall c \in \{10\text{ absent classes}\}$, $\text{True Positives} = 0 \implies F_1 = 0.000000000000$. Not a single absent class has non-zero F1.

### Task 7: Check rounding only after using unrounded values
The difference between 5.2811% and 5.1422% is $+0.138977%$, which is not a rounding artifact. Rounding to 3 decimals only yields 5.281% vs 5.142%.

### Task 8: Identify the exact source of discrepancy
The call `precision_recall_fscore_support(ground_truth_indices, preds, average="macro", zero_division=0)` in `exp_10_controlled_visual_input_sensitivity.py` did not pass `labels=range(38)`. As a result, scikit-learn defaulted to the union of ground truth and predictions, which had 37 classes for C13.

### Task 9: Verify C01 using the same calculation
In C01, sample `img_1823` was predicted as `potato__healthy`. All 10 absent classes had $\ge 1$ prediction, so the union size was $K=38$.
$$\text{Macro F1}_{\text{C01, 28}} = \frac{2.090278151910}{28} = 7.465279\%$$
$$\text{Macro F1}_{\text{C01, 38}} = \frac{2.090278151910}{38} = 5.500732\%$$
$$7.465279\% \times \frac{28}{38} = 5.500732\% \quad \text{(Exact match)}$$

### Task 10: Determine whether Exp-10 / Exp-10A reports require correction
- **Accuracy and Statistical Inference:** Unaffected. McNemar tests and paired accuracy differences were computed sample-by-sample on $N=2,554$ images without class averaging.
- **Superiority of Center Crop (C03):** Confirmed and even stronger on a true 38-class basis (+1.1636% vs C13, compared to +1.0246% under the variable denominator).
- **Documentation Recommendation:** Preserve existing Exp-10/10A files as historical records, and cite this reconciliation audit for the clarified 28-class (6.98%) and true 38-class (5.14%) canonical values.

---

## 4. Full Survey Across All 13 Conditions in Exp-10

We surveyed all 13 conditions in Exp-10. Crucially, sample `img_1823` is the **only image in all of PlantDoc** that is ever predicted as `potato__healthy`:
- In **5 conditions** (C01, C03, C06, C08, C10), `img_1823` was predicted as `potato__healthy` $\implies K=38$ (sklearn divided by 38).
- In **8 conditions** (C02, C04, C05, C07, C09, C11, C12, C13), `img_1823` was predicted as another class $\implies K=37$ (sklearn divided by 37, causing $+0.135\%$ to $+0.156\%$ artifactual inflation).

| Condition ID | Condition Name | Acc (%) | $\sum F_1$ (28) | Macro $F_1$ (28-class) | True Macro $F_1$ (38-class) | Sklearn Default Macro $F_1$ | Union $K$ | `potato__healthy` Count | Discrepancy (Sklearn - True 38) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `C01_baseline_historical` | Historical Baseline | 9.24% | 2.0903 | 7.4653% | **5.5007%** | 5.5007% | 38 | 1 (`img_1823`) | +0.0000% |
| `C02_geom_direct_resize` | Direct Resize | 8.89% | 2.1949 | 7.8388% | **5.7759%** | 5.9320% | 37 | 0 | +0.1561% |
| `C03_geom_center_crop` | Center Square Crop | 10.61% | 2.3962 | 8.5578% | **6.3057%** | 6.3057% | 38 | 1 (`img_1823`) | +0.0000% |
| `C04_geom_reflect_pad` | Reflect Padding | 7.87% | 1.8928 | 6.7600% | **4.9810%** | 5.1156% | 37 | 0 | +0.1346% |
| `C05_photo_brightness_0_90`| Brightness 0.90x | 9.01% | 2.1987 | 7.8524% | **5.7860%** | 5.9424% | 37 | 0 | +0.1564% |
| `C06_photo_brightness_1_10`| Brightness 1.10x | 8.65% | 2.0069 | 7.1675% | **5.2813%** | 5.2813% | 38 | 1 (`img_1823`) | +0.0000% |
| `C07_photo_contrast_0_90`  | Contrast 0.90x | 9.12% | 2.0799 | 7.4283% | **5.4735%** | 5.6214% | 37 | 0 | +0.1479% |
| `C08_photo_contrast_1_10`  | Contrast 1.10x | 8.26% | 1.9316 | 6.8986% | **5.0832%** | 5.0832% | 38 | 1 (`img_1823`) | +0.0000% |
| `C09_photo_saturation_0_80`| Saturation 0.80x | 9.16% | 2.1600 | 7.7144% | **5.6843%** | 5.8379% | 37 | 0 | +0.1536% |
| `C10_photo_saturation_1_20`| Saturation 1.20x | 8.69% | 1.9481 | 6.9576% | **5.1267%** | 5.1267% | 38 | 1 (`img_1823`) | +0.0000% |
| `C11_opt_gaussian_blur_r1` | Gaussian Blur | 8.18% | 1.9611 | 7.0039% | **5.1608%** | 5.3002% | 37 | 0 | +0.1395% |
| `C12_opt_jpeg_q80`         | JPEG Q80 | 8.77% | 2.0654 | 7.3763% | **5.4352%** | 5.5821% | 37 | 0 | +0.1469% |
| `C13_raw_standard_control` | Matched Raw Control | 8.57% | 1.9540 | 6.9786% | **5.1422%** | 5.2811% | 37 | 0 | +0.1390% |

---

## 5. Artifacts and Generated Data Files

1. **[`reconciliation_report.md`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_10a_macro_f1_reconciliation/reconciliation_report.md)**: Full audit report.
2. **[`exact_class_f1_values.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_10a_macro_f1_reconciliation/exact_class_f1_values.csv)**: Per-class metrics for all 38 classes.
3. **[`calculation_verification.csv`](file:///c:/Users/Mahesh%20Kumar%20Mahato/Desktop/Plant%20Disease%20Detection/ml/experiments/evaluation/exp_10a_macro_f1_reconciliation/calculation_verification.csv)**: Complete 13-condition mathematical reconciliation table.