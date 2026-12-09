# Checkpoint Baseline Audit Report — FG-PRODUCTION-STABILIZATION-001

Recorded strictly read-only before Stage 1, 2, or 3 stabilization edits.

## 1. Repository State

- Active Commit: `9fbb51d` (`feat(ml,app): complete Track A honest calibration/UI and Track B field adaptation`)
- Working Tree: Clean (`git status --short` empty)
- Active Production Checkpoint Setting (`backend/app/core/config.py`):
  - `MODEL_CHECKPOINT_PATH` default: `ml/experiments/checkpoints/exp_b_field_adapted/best_model.pth`
  - `CALIBRATION_TEMPERATURE` default: `0.947004`
  - `HIGH_CONFIDENCE_THRESHOLD`: `0.80` (`HIGH_ENTROPY_THRESHOLD=0.85`, `HIGH_MARGIN_THRESHOLD=0.45`)
  - `CONFIDENCE_THRESHOLD`: `0.45` (`ENTROPY_THRESHOLD=1.80`, `MIN_MARGIN_THRESHOLD=0.10`)
  - `OOD_MIN_LOGIT_GAP_MEAN`: `3.20` (`OOD_MAX_ENTROPY=2.30`, `SPECIES_MISMATCH_MAX_PROB=0.70`)

## 2. Protected Checkpoints

| Checkpoint | Path | File Size (Bytes) | Creation Time (UTC) | Last Write Time (UTC) | Verified SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Track A (Original)** | `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth` | `11,574,168` (`11.04 MB`) | `2026-11-18 17:07:03` | `2026-11-21 11:43:03` | `FB90487085BB1CF3B3079BD215CA8F0A2672B3CD68623B324E6AB991906336F7` |
| **Track B (Active Production)** | `ml/experiments/checkpoints/exp_b_field_adapted/best_model.pth` | `11,573,592` (`11.04 MB`) | `2026-12-09 10:52:25` | `2026-12-09 10:52:25` | `C30EAD5CCFB609D2C8B8787CF902E93613382C903133A88140EC9A73832275A2` |

## 3. Existing Local SQLite Database Inspection

- Path: `backend/runtime/plantdiseaseai.db`
- Size: `114,688` bytes
- Tables: `prediction_history`
- Existing Row Count: `128` records (preserved untouched; migration utility to be added without destructive edits).
