# PlantDoc to Canonical Class Mapping Audit (Exp-7)

**Source Configuration:** `ml/configs/class_mapping.yaml`  
**External Dataset:** PlantDoc (Singh et al., 2020)  
**Audit Timestamp:** 2026-11-21T18:22:35.004966+00:00  

---

## 1. Class Mapping Inventory & Biological Scrutiny

| PlantDoc Original Label | Canonical Class | Samples | Match Quality | Biological Scrutiny & Potential Risk |
| :--- | :--- | :---: | :---: | :--- |
| `Apple leaf` | `apple__healthy` | 91 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Apple rust leaf` | `apple__cedar_apple_rust` | 88 | **Taxonomic Discrepancy** | PlantDoc collected in India/wild internet sources. True Cedar Apple Rust is caused by *G. juniperi-virginianae* (North America). Field rust may be Japanese apple rust (*G. yamadae*). |
| `Apple Scab Leaf` | `apple__apple_scab` | 93 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Bell_pepper leaf` | `pepper_bell__healthy` | 61 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Bell_pepper leaf spot` | `pepper_bell__bacterial_spot` | 71 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Blueberry leaf` | `blueberry__healthy` | 114 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Cherry leaf` | `cherry__healthy` | 57 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Corn Gray leaf spot` | `corn__cercospora_gray_leaf_spot` | 66 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Corn leaf blight` | `corn__northern_leaf_blight` | 190 | **Broad Labeling** | Field corn blight may include Southern corn leaf blight (*Bipolaris maydis*) or Anthracnose, but mapped strictly to Northern Corn Leaf Blight (*Exserohilum turcicum*). |
| `Corn rust leaf` | `corn__common_rust` | 116 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `grape leaf` | `grape__healthy` | 69 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `grape leaf black rot` | `grape__black_rot` | 64 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Peach leaf` | `peach__healthy` | 111 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Potato leaf early blight` | `potato__early_blight` | 113 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Potato leaf late blight` | `potato__late_blight` | 102 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Raspberry leaf` | `raspberry__healthy` | 119 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Soyabean leaf` | `soybean__healthy` | 65 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Squash Powdery mildew leaf` | `squash__powdery_mildew` | 130 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Strawberry leaf` | `strawberry__healthy` | 96 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Tomato Early blight leaf` | `tomato__early_blight` | 86 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato leaf` | `tomato__healthy` | 63 | **Assumption / Potential Noise** | Wild outdoor leaf labeled with species name only assumed healthy; field leaves frequently have insect damage or abiotic blemishes. |
| `Tomato leaf bacterial spot` | `tomato__bacterial_spot` | 110 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato leaf late blight` | `tomato__late_blight` | 110 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato leaf mosaic virus` | `tomato__tomato_mosaic_virus` | 54 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato leaf yellow virus` | `tomato__tomato_yellow_leaf_curl_virus` | 75 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato mold leaf` | `tomato__leaf_mold` | 90 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato Septoria leaf spot` | `tomato__septoria_leaf_spot` | 148 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |
| `Tomato two spotted spider mites leaf` | `tomato__spider_mites_two_spotted` | 2 | **Exact Botanical Match** | Symptom and pathogen match canonical definition. |

---

## 2. Model Classes Missing from PlantDoc

The following **10 canonical classes** exist in the 38-class AgriVision-CNN checkpoint but have **0 true examples in PlantDoc**:

- `apple__black_rot`
- `cherry__powdery_mildew`
- `corn__healthy`
- `grape__esca_black_measles`
- `grape__leaf_blight_isariopsis`
- `orange__huanglongbing_citrus_greening`
- `peach__bacterial_spot`
- `potato__healthy`
- `strawberry__leaf_scorch`
- `tomato__target_spot`

> **Critical Observation:** Despite having zero ground-truth examples in PlantDoc, the model predicted `strawberry__leaf_scorch` **274 times**, `peach__bacterial_spot` **191 times**, and `grape__esca_black_measles` **87 times** (total **552 guaranteed false positives**, 21.6% of the dataset).