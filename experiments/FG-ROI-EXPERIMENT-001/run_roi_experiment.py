"""FG-ROI-EXPERIMENT-001: Foliage Region Cropping Evaluation Script.

Isolated experimental evaluation of Foliage ROI Cropping vs Whole-Image Baseline.
Strictly read-only with respect to production code, datasets, and checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(os.getcwd())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings
from backend.app.services.model_service import ModelService
from backend.app.services.uncertainty_service import UncertaintyService
from backend.app.services.leaf_validation_service import LeafValidationService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FG-ROI-EXPERIMENT-001")

EXP_DIR = PROJECT_ROOT / "experiments" / "FG-ROI-EXPERIMENT-001"
VISUAL_DIR = EXP_DIR / "visual_comparison"


def extract_foliage_roi(
    rgb_image: Image.Image,
    min_foliage_ratio: float = 0.02,
    margin_ratio: float = 0.10,
    min_box_dim: int = 20,
) -> Tuple[bool, Optional[Image.Image], Optional[Tuple[int, int, int, int]], Optional[str], Dict[str, Any]]:
    """Extract contiguous foliage bounding-box ROI using OpenCV color & morphology.

    Returns:
        (success, cropped_pil, (x1, y1, x2, y2), failure_reason, stats)
    """
    arr = np.array(rgb_image.convert("RGB"))
    h, w, _ = arr.shape
    total_pixels = h * w

    # Step 1: Color thresholding matching LeafValidationService
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Green/yellow foliage + necrotic brown lesions
    foliage_mask = (
        ((h_chan >= 20) & (h_chan <= 95) & (s_chan >= 35) & (v_chan >= 30))
        | (
            (h_chan >= 10)
            & (h_chan < 20)
            & (s_chan >= 45)
            & (v_chan >= 30)
            & (v_chan <= 210)
        )
    ).astype(np.uint8)

    raw_foliage_pixels = int(np.sum(foliage_mask))
    raw_foliage_ratio = raw_foliage_pixels / float(total_pixels)

    # Step 2: Morphological opening (5x5 ellipse) to remove noise speckles
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    contiguous_mask = cv2.morphologyEx(foliage_mask, cv2.MORPH_OPEN, open_kernel)
    contiguous_pixels = int(np.sum(contiguous_mask > 0))
    contiguous_ratio = contiguous_pixels / float(total_pixels)

    stats = {
        "original_w": w,
        "original_h": h,
        "raw_foliage_ratio": round(raw_foliage_ratio, 4),
        "contiguous_foliage_ratio": round(contiguous_ratio, 4),
    }

    # Check failure conditions
    if contiguous_pixels == 0:
        return False, None, None, "empty_foliage_mask", stats

    if contiguous_ratio < min_foliage_ratio:
        return False, None, None, f"implausibly_small_foliage_{contiguous_ratio:.4f}", stats

    # Step 3: Find external contours
    contours, _ = cv2.findContours(contiguous_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, None, None, "no_contours_found", stats

    # Filter out tiny noise contours (< 0.1% of image area and < 50 pixels)
    min_contour_area = max(50.0, 0.001 * total_pixels)
    sig_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]
    if not sig_contours:
        return False, None, None, "all_contours_below_significance_threshold", stats

    # Step 4: Overall enclosing bounding box of all significant foliage
    all_pts = np.concatenate(sig_contours, axis=0)
    x, y, bw, bh = cv2.boundingRect(all_pts)

    # Step 5: Add safety margin to prevent severing outer necrotic borders
    dx = int(bw * margin_ratio)
    dy = int(bh * margin_ratio)
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(w, x + bw + dx)
    y2 = min(h, y + bh + dy)

    crop_w = x2 - x1
    crop_h = y2 - y1

    stats.update({
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "crop_area_fraction": round((crop_w * crop_h) / float(total_pixels), 4),
        "num_significant_contours": len(sig_contours),
    })

    if crop_w < min_box_dim or crop_h < min_box_dim:
        return False, None, (x1, y1, x2, y2), "degenerate_bounding_box", stats

    cropped_arr = arr[y1:y2, x1:x2]
    cropped_pil = Image.fromarray(cropped_arr)

    return True, cropped_pil, (x1, y1, x2, y2), None, stats


def create_visual_comparison_grid(
    original_pil: Image.Image,
    bbox: Optional[Tuple[int, int, int, int]],
    cropped_pil: Optional[Image.Image],
    save_path: Path,
    title_text: str = "",
) -> None:
    """Generate 5-panel composite visual comparison image as required by Directive Section 4."""
    arr = np.array(original_pil.convert("RGB"))
    h, w, _ = arr.shape

    # Panel 1: Original
    p1 = arr.copy()

    # Panel 2: Detected foliage mask
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    foliage_mask = (
        ((h_chan >= 20) & (h_chan <= 95) & (s_chan >= 35) & (v_chan >= 30))
        | (
            (h_chan >= 10)
            & (h_chan < 20)
            & (s_chan >= 45)
            & (v_chan >= 30)
            & (v_chan <= 210)
        )
    ).astype(np.uint8)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    contiguous_mask = cv2.morphologyEx(foliage_mask, cv2.MORPH_OPEN, open_kernel)
    p2 = np.zeros_like(arr)
    p2[contiguous_mask > 0] = [34, 197, 94]  # Bright green

    # Panel 3: ROI Bounding Box on Original
    p3 = arr.copy()
    if bbox:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(p3, (x1, y1), (x2, y2), (239, 68, 68), max(2, int(min(h, w) * 0.005)))

    # Panel 4: Cropped ROI (resized with letterboxing to match target height)
    target_dim = 400
    if cropped_pil:
        c_arr = np.array(cropped_pil.convert("RGB"))
        ch, cw, _ = c_arr.shape
        scale = target_dim / max(ch, cw)
        nw, nh = int(cw * scale), int(ch * scale)
        c_resized = cv2.resize(c_arr, (nw, nh), interpolation=cv2.INTER_AREA)
        p4 = np.full((target_dim, target_dim, 3), 128, dtype=np.uint8)
        off_x = (target_dim - nw) // 2
        off_y = (target_dim - nh) // 2
        p4[off_y:off_y+nh, off_x:off_x+nw] = c_resized
    else:
        p4 = np.full((target_dim, target_dim, 3), 64, dtype=np.uint8)
        cv2.putText(p4, "ROI FAILED", (50, target_dim // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Panel 5: Original with excluded regions shaded dark red/gray
    p5 = arr.copy()
    if bbox:
        x1, y1, x2, y2 = bbox
        dark_overlay = (arr.astype(np.float32) * 0.25).astype(np.uint8)
        dark_overlay[y1:y2, x1:x2] = arr[y1:y2, x1:x2]
        cv2.rectangle(dark_overlay, (x1, y1), (x2, y2), (0, 255, 255), max(2, int(min(h, w) * 0.005)))
        p5 = dark_overlay

    # Resize all panels to target_dim x target_dim for uniform montage
    def fit_square(img_arr: np.ndarray) -> np.ndarray:
        ih, iw, _ = img_arr.shape
        sc = target_dim / max(ih, iw)
        nw, nh = int(iw * sc), int(ih * sc)
        resized = cv2.resize(img_arr, (nw, nh), interpolation=cv2.INTER_AREA)
        sq = np.full((target_dim, target_dim, 3), 32, dtype=np.uint8)
        ox = (target_dim - nw) // 2
        oy = (target_dim - nh) // 2
        sq[oy:oy+nh, ox:ox+nw] = resized
        return sq

    sq1 = fit_square(p1)
    sq2 = fit_square(p2)
    sq3 = fit_square(p3)
    sq4 = fit_square(p4)
    sq5 = fit_square(p5)

    # Label banners on top of each panel
    labels = ["1. Original Image", "2. Foliage Mask", "3. ROI BBox", "4. Cropped ROI", "5. Excluded Regions"]
    panels = [sq1, sq2, sq3, sq4, sq5]
    for p, lbl in zip(panels, labels):
        cv2.rectangle(p, (0, 0), (target_dim, 32), (0, 0, 0), -1)
        cv2.putText(p, lbl, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # Assemble horizontal strip
    montage = np.hstack(panels)

    # Top title banner
    header = np.zeros((48, montage.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, title_text[:140], (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    final_img = np.vstack([header, montage])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))


def evaluate_dataset(
    manifest_df: pd.DataFrame,
    dataset_name: str,
    model_service: ModelService,
    uncertainty_service: UncertaintyService,
    leaf_validation_service: LeafValidationService,
    limit: Optional[int] = None,
    batch_size: int = 64,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run dual evaluation (Group A Baseline vs Group B Foliage ROI) using batched GPU inference."""
    logger.info("Evaluating dataset: %s (total rows: %d, batch_size=%d)...", dataset_name, len(manifest_df), batch_size)
    records: List[Dict[str, Any]] = []

    # Filter rows up to limit
    rows_to_process = manifest_df.iloc[:limit] if limit else manifest_df

    t0_all = time.time()
    n_total = len(rows_to_process)

    from concurrent.futures import ThreadPoolExecutor

    def process_row_worker(row_tuple):
        _, row = row_tuple
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = PROJECT_ROOT / img_path

        gt_class = str(row["canonical_class"])
        is_healthy_gt = bool(row["is_healthy"])
        plant_category = str(row["plant_category"])
        disease_label = str(row["disease_label"])

        if not img_path.exists():
            return None

        try:
            with Image.open(img_path) as orig_pil:
                orig_pil = orig_pil.convert("RGB")
                orig_w, orig_h = orig_pil.size

                val_res = leaf_validation_service.validate_image(orig_pil)
                is_valid_leaf = val_res.is_valid_leaf
                val_status = val_res.status
                val_reasons = "; ".join(val_res.rejection_reasons)

                tensor_a = model_service.preprocess_image(orig_pil)

                roi_success, roi_pil, roi_box, roi_fail_reason, roi_stats = extract_foliage_roi(orig_pil)
                if roi_success and roi_pil:
                    tensor_b = model_service.preprocess_image(roi_pil)
                else:
                    tensor_b = tensor_a.clone()

                item_meta = {
                    "dataset": dataset_name,
                    "image_filename": row["image_filename"],
                    "image_path": str(img_path),
                    "canonical_class": gt_class,
                    "is_healthy_gt": is_healthy_gt,
                    "plant_category": plant_category,
                    "disease_label": disease_label,
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "is_valid_leaf": is_valid_leaf,
                    "val_status": val_status,
                    "val_reasons": val_reasons,
                    "roi_success": roi_success,
                    "roi_fail_reason": roi_fail_reason,
                    "roi_box": roi_box,
                    "crop_area_fraction": roi_stats.get("crop_area_fraction", 0.0),
                }
                return item_meta, tensor_a, tensor_b
        except Exception as err:
            logger.exception("Error preparing %s: %s", img_path, err)
            return None

    # Process in batches of batch_size
    with ThreadPoolExecutor(max_workers=4) as executor:
        for b_start in range(0, n_total, batch_size):
            b_end = min(b_start + batch_size, n_total)
            batch_slice = rows_to_process.iloc[b_start:b_end]

            results = list(executor.map(process_row_worker, batch_slice.iterrows()))
            valid_results = [r for r in results if r is not None]

            if not valid_results:
                continue

            batch_items = [r[0] for r in valid_results]
            batch_tensors_a = [r[1] for r in valid_results]
            batch_tensors_b = [r[2] for r in valid_results]

            # Batched Forward Pass on GPU
            t_fwd_start = time.perf_counter()
            stacked_a = torch.cat(batch_tensors_a, dim=0).to(model_service.device)
            stacked_b = torch.cat(batch_tensors_b, dim=0).to(model_service.device)

            with model_service.lock:
                model_service.model.eval()
                with torch.no_grad():
                    logits_a_all = model_service.model(stacked_a).cpu().numpy()
                    logits_b_all = model_service.model(stacked_b).cpu().numpy()

            from ml.src.evaluation.calibration import softmax_numpy
            probs_a_all = softmax_numpy(logits_a_all, temperature=model_service.temperature)
            probs_b_all = softmax_numpy(logits_b_all, temperature=model_service.temperature)

            fwd_time_ms_per_item = ((time.perf_counter() - t_fwd_start) * 1000.0) / float(len(batch_items))

            # Evaluate individual outcomes
            for i, meta in enumerate(batch_items):
                is_valid_leaf = meta["is_valid_leaf"]
                val_status = meta["val_status"]
                gt_class = meta["canonical_class"]

                # Group A
                if not is_valid_leaf:
                    group_a_status = val_status
                    group_a_accepted = False
                    group_a_pred_class = None
                    group_a_conf = 0.0
                    group_a_entropy = 0.0
                    group_a_margin = 0.0
                    group_a_energy = 0.0
                    group_a_correct = False
                else:
                    logits_a = logits_a_all[i]
                    probs_a = probs_a_all[i]
                    unc_a = uncertainty_service.evaluate(probs_a, logits_a)
                    pred_idx_a = int(np.argmax(probs_a))
                    group_a_pred_class = model_service.class_names[pred_idx_a]
                    group_a_conf = float(probs_a[pred_idx_a])
                    group_a_entropy = float(unc_a["entropy"])
                    group_a_margin = float(unc_a["margin"])
                    max_l_a = np.max(logits_a)
                    group_a_energy = float(- (max_l_a + np.log(np.sum(np.exp(logits_a - max_l_a)))))

                    if unc_a["is_uncertain"]:
                        group_a_status = "uncertain"
                        group_a_accepted = False
                        group_a_correct = False
                    else:
                        pred_meta = model_service.get_class_metadata(group_a_pred_class)
                        group_a_status = "healthy" if pred_meta["is_healthy"] else "disease_detected"
                        group_a_accepted = True
                        group_a_correct = (group_a_pred_class == gt_class)

                # Group B
                roi_success = meta["roi_success"]
                roi_fail_reason = meta["roi_fail_reason"]
                if not is_valid_leaf:
                    group_b_status = val_status
                    group_b_accepted = False
                    group_b_pred_class = None
                    group_b_conf = 0.0
                    group_b_entropy = 0.0
                    group_b_margin = 0.0
                    group_b_energy = 0.0
                    group_b_correct = False
                elif not roi_success:
                    group_b_status = f"roi_failed_{roi_fail_reason}"
                    group_b_accepted = False
                    group_b_pred_class = None
                    group_b_conf = 0.0
                    group_b_entropy = 0.0
                    group_b_margin = 0.0
                    group_b_energy = 0.0
                    group_b_correct = False
                else:
                    logits_b = logits_b_all[i]
                    probs_b = probs_b_all[i]
                    unc_b = uncertainty_service.evaluate(probs_b, logits_b)
                    pred_idx_b = int(np.argmax(probs_b))
                    group_b_pred_class = model_service.class_names[pred_idx_b]
                    group_b_conf = float(probs_b[pred_idx_b])
                    group_b_entropy = float(unc_b["entropy"])
                    group_b_margin = float(unc_b["margin"])
                    max_l_b = np.max(logits_b)
                    group_b_energy = float(- (max_l_b + np.log(np.sum(np.exp(logits_b - max_l_b)))))

                    if unc_b["is_uncertain"]:
                        group_b_status = "uncertain"
                        group_b_accepted = False
                        group_b_correct = False
                    else:
                        pred_meta = model_service.get_class_metadata(group_b_pred_class)
                        group_b_status = "healthy" if pred_meta["is_healthy"] else "disease_detected"
                        group_b_accepted = True
                        group_b_correct = (group_b_pred_class == gt_class)

                # Fallback
                if group_b_accepted:
                    fallback_accepted = True
                    fallback_pred_class = group_b_pred_class
                    fallback_correct = group_b_correct
                else:
                    fallback_accepted = group_a_accepted
                    fallback_pred_class = group_a_pred_class
                    fallback_correct = group_a_correct

                records.append({
                    "dataset": meta["dataset"],
                    "image_filename": meta["image_filename"],
                    "image_path": meta["image_path"],
                    "canonical_class": meta["canonical_class"],
                    "is_healthy_gt": meta["is_healthy_gt"],
                    "plant_category": meta["plant_category"],
                    "disease_label": meta["disease_label"],
                    "orig_w": meta["orig_w"],
                    "orig_h": meta["orig_h"],
                    "is_valid_leaf": meta["is_valid_leaf"],
                    "leaf_val_status": meta["val_status"],
                    "leaf_val_reasons": meta["val_reasons"],
                    "roi_success": meta["roi_success"],
                    "roi_failure_reason": meta["roi_fail_reason"] or "none",
                    "roi_box": str(meta["roi_box"]) if meta["roi_box"] else "none",
                    "crop_area_fraction": meta["crop_area_fraction"],
                    # Group A
                    "group_a_status": group_a_status,
                    "group_a_accepted": group_a_accepted,
                    "group_a_pred_class": group_a_pred_class,
                    "group_a_conf": round(group_a_conf, 4),
                    "group_a_entropy": round(group_a_entropy, 4),
                    "group_a_margin": round(group_a_margin, 4),
                    "group_a_energy": round(group_a_energy, 4),
                    "group_a_correct": group_a_correct,
                    "group_a_time_ms": round(fwd_time_ms_per_item, 2),
                    # Group B
                    "group_b_status": group_b_status,
                    "group_b_accepted": group_b_accepted,
                    "group_b_pred_class": group_b_pred_class,
                    "group_b_conf": round(group_b_conf, 4),
                    "group_b_entropy": round(group_b_entropy, 4),
                    "group_b_margin": round(group_b_margin, 4),
                    "group_b_energy": round(group_b_energy, 4),
                    "group_b_correct": group_b_correct,
                    "group_b_time_ms": round(fwd_time_ms_per_item, 2),
                    # Fallback
                    "fallback_accepted": fallback_accepted,
                    "fallback_pred_class": fallback_pred_class,
                    "fallback_correct": fallback_correct,
                    "fallback_conf": group_b_conf if group_b_accepted else group_a_conf,
                    "fallback_time_ms": round(fwd_time_ms_per_item * (1.0 if group_b_accepted else 2.0), 2),
                })

            logger.info("Processed %d / %d images (elapsed: %.1fs, %.1f imgs/s)", b_end, n_total, time.time() - t0_all, b_end / (time.time() - t0_all))

    results_df = pd.DataFrame(records)
    logger.info("Completed %s evaluation in %.2fs (%d records)", dataset_name, time.time() - t0_all, len(results_df))
    return results_df, {}
    logger.info("Completed %s evaluation in %.2fs (%d records)", dataset_name, time.time() - t0_all, len(results_df))
    return results_df, {}


def compute_metrics(df: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    """Compute comprehensive accuracy, coverage, and uncertainty metrics for Group A or B."""
    total = len(df)
    if total == 0:
        return {}

    accepted_col = f"{prefix}_accepted"
    correct_col = f"{prefix}_correct"
    conf_col = f"{prefix}_conf"
    pred_col = f"{prefix}_pred_class"
    time_col = f"{prefix}_time_ms"

    accepted_df = df[df[accepted_col] == True]
    accepted_count = len(accepted_df)
    rejected_count = total - accepted_count
    rejection_rate = rejected_count / float(total)

    if accepted_count > 0:
        accuracy_accepted = accepted_df[correct_col].mean()
        # High confidence incorrect (> 0.80)
        high_conf_incorrect = len(accepted_df[(accepted_df[correct_col] == False) & (accepted_df[conf_col] >= 0.80)])
    else:
        accuracy_accepted = 0.0
        high_conf_incorrect = 0

    # Overall dataset exact accuracy (accepted & correct / total)
    overall_exact_acc = df[correct_col].sum() / float(total)

    # Healthy vs Diseased binary metrics on accepted
    if accepted_count > 0:
        accepted_df_copy = accepted_df.copy()
        accepted_df_copy["is_pred_healthy"] = accepted_df_copy[pred_col].apply(lambda c: "healthy" in str(c).lower())
        binary_correct = (accepted_df_copy["is_pred_healthy"] == accepted_df_copy["is_healthy_gt"]).sum()
        binary_acc = binary_correct / float(accepted_count)
    else:
        binary_acc = 0.0

    mean_time_ms = df[time_col].mean() if time_col in df.columns else 0.0

    return {
        "total_images": total,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "rejection_rate": round(rejection_rate, 4),
        "accuracy_on_accepted": round(float(accuracy_accepted), 4),
        "overall_exact_accuracy": round(float(overall_exact_acc), 4),
        "binary_healthy_diseased_acc_on_accepted": round(float(binary_acc), 4),
        "high_conf_incorrect_count": int(high_conf_incorrect),
        "mean_inference_time_ms": round(float(mean_time_ms), 2),
    }


def compute_per_class_metrics(df: pd.DataFrame, class_names: List[str]) -> pd.DataFrame:
    """Compute per-class precision, recall, and accuracy comparisons between Group A and B."""
    rows = []
    datasets = df["dataset"].unique()
    for dset in datasets:
        sub_df = df[df["dataset"] == dset]
        classes_present = sorted(sub_df["canonical_class"].unique())
        for c in classes_present:
            c_df = sub_df[sub_df["canonical_class"] == c]
            total_n = len(c_df)
            if total_n == 0:
                continue

            # Group A
            a_acc_df = c_df[c_df["group_a_accepted"] == True]
            a_accepted = len(a_acc_df)
            a_correct = int(c_df["group_a_correct"].sum())
            a_acc_on_acc = (a_correct / float(a_accepted)) if a_accepted > 0 else 0.0
            a_overall_acc = a_correct / float(total_n)

            # Group B
            b_acc_df = c_df[c_df["group_b_accepted"] == True]
            b_accepted = len(b_acc_df)
            b_correct = int(c_df["group_b_correct"].sum())
            b_acc_on_acc = (b_correct / float(b_accepted)) if b_accepted > 0 else 0.0
            b_overall_acc = b_correct / float(total_n)

            # Fallback
            fb_acc_df = c_df[c_df["fallback_accepted"] == True]
            fb_accepted = len(fb_acc_df)
            fb_correct = int(c_df["fallback_correct"].sum())
            fb_overall_acc = fb_correct / float(total_n)

            rows.append({
                "dataset": dset,
                "canonical_class": c,
                "total_samples": total_n,
                "group_a_accepted": a_accepted,
                "group_a_correct": a_correct,
                "group_a_acc_on_accepted": round(a_acc_on_acc, 4),
                "group_a_overall_acc": round(a_overall_acc, 4),
                "group_b_accepted": b_accepted,
                "group_b_correct": b_correct,
                "group_b_acc_on_accepted": round(b_acc_on_acc, 4),
                "group_b_overall_acc": round(b_overall_acc, 4),
                "delta_overall_acc": round(b_overall_acc - a_overall_acc, 4),
                "fallback_overall_acc": round(fb_overall_acc, 4),
            })

    return pd.DataFrame(rows)


def build_confusion_matrix(df: pd.DataFrame, class_names: List[str], prefix: str) -> pd.DataFrame:
    """Build confusion matrix including an explicit column for rejected/uncertain samples."""
    pred_col = f"{prefix}_pred_class"
    accepted_col = f"{prefix}_accepted"

    cols = list(class_names) + ["REJECTED_OR_UNCERTAIN"]
    cm_dict = {c: {col: 0 for col in cols} for c in class_names}

    for _, row in df.iterrows():
        gt = row["canonical_class"]
        if gt not in cm_dict:
            cm_dict[gt] = {col: 0 for col in cols}

        if not row[accepted_col]:
            cm_dict[gt]["REJECTED_OR_UNCERTAIN"] += 1
        else:
            p = row[pred_col]
            if p in cm_dict[gt]:
                cm_dict[gt][p] += 1
            else:
                cm_dict[gt]["REJECTED_OR_UNCERTAIN"] += 1

    cm_df = pd.DataFrame.from_dict(cm_dict, orient="index")
    cm_df.index.name = "ground_truth_class"
    return cm_df


def main():
    parser = argparse.ArgumentParser(description="Run FG-ROI-EXPERIMENT-001 Foliage ROI Evaluation")
    parser.add_argument("--pv-limit", type=int, default=None, help="Optional limit for PlantVillage test set")
    parser.add_argument("--pd-limit", type=int, default=None, help="Optional limit for PlantDoc test set")
    args = parser.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Initialize services with verified checkpoint
    logger.info("Initializing production services...")
    settings = Settings()
    ms = ModelService(settings)
    if not ms.initialize():
        logger.error("Failed to initialize ModelService! %s", ms.status_detail)
        return 1

    us = UncertaintyService(settings)
    ls = LeafValidationService()

    # 2. Load manifest
    manifest_path = PROJECT_ROOT / "ml" / "data" / "metadata" / "split_manifest.csv"
    logger.info("Loading split manifest from %s...", manifest_path)
    manifest = pd.read_csv(manifest_path)

    # Filter official test splits
    pv_test = manifest[(manifest["dataset_source"] == "plantvillage") & (manifest["assigned_split"] == "test")]
    pd_test = manifest[(manifest["dataset_source"] == "plantdoc") & (manifest["assigned_split"] == "external_plantdoc")]

    # For PlantDoc, verify images against test folder on disk
    pd_test_folder = PROJECT_ROOT / "ml" / "data" / "raw" / "plantdoc" / "PlantDoc-Dataset" / "test"
    pd_test_disk_paths = set()
    for root, _, files in os.walk(pd_test_folder):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                pd_test_disk_paths.add(os.path.normpath(os.path.join(root, f)).lower())

    # Map manifest rows to test folder
    pd_test_filtered = pd_test[pd_test["image_path"].apply(
        lambda p: os.path.normpath(str(PROJECT_ROOT / p)).lower() in pd_test_disk_paths
    )].copy()
    logger.info("PlantVillage official test images: %d", len(pv_test))
    logger.info("PlantDoc official test images matched: %d", len(pd_test_filtered))

    # 3. Run evaluations
    pv_results_df, _ = evaluate_dataset(pv_test, "plantvillage", ms, us, ls, limit=args.pv_limit)
    pd_results_df, _ = evaluate_dataset(pd_test_filtered, "plantdoc", ms, us, ls, limit=args.pd_limit)

    all_results = pd.concat([pv_results_df, pd_results_df], ignore_index=True)
    raw_results_path = EXP_DIR / "all_evaluation_predictions.csv"
    all_results.to_csv(raw_results_path, index=False)
    logger.info("Saved raw predictions to %s", raw_results_path)

    # 4. Compute Metrics Comparison table
    comp_rows = []
    for dname, ddf in [("PlantVillage (Test)", pv_results_df), ("PlantDoc (Test)", pd_results_df)]:
        ma = compute_metrics(ddf, "group_a")
        mb = compute_metrics(ddf, "group_b")
        mfb = compute_metrics(ddf, "fallback")

        roi_success_rate = ddf["roi_success"].mean()

        comp_rows.append({
            "dataset": dname,
            "metric": "Total Evaluated Images",
            "group_a_baseline": ma["total_images"],
            "group_b_foliage_roi": mb["total_images"],
            "delta_b_minus_a": 0,
            "group_b_with_fallback": mfb["total_images"],
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "ROI Extraction Success Rate (%)",
            "group_a_baseline": "N/A",
            "group_b_foliage_roi": round(roi_success_rate * 100.0, 2),
            "delta_b_minus_a": "N/A",
            "group_b_with_fallback": "100.0%",
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Accepted Predictions",
            "group_a_baseline": ma["accepted_count"],
            "group_b_foliage_roi": mb["accepted_count"],
            "delta_b_minus_a": mb["accepted_count"] - ma["accepted_count"],
            "group_b_with_fallback": mfb["accepted_count"],
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Rejected Predictions",
            "group_a_baseline": ma["rejected_count"],
            "group_b_foliage_roi": mb["rejected_count"],
            "delta_b_minus_a": mb["rejected_count"] - ma["rejected_count"],
            "group_b_with_fallback": mfb["rejected_count"],
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Rejection Rate (%)",
            "group_a_baseline": round(ma["rejection_rate"] * 100.0, 2),
            "group_b_foliage_roi": round(mb["rejection_rate"] * 100.0, 2),
            "delta_b_minus_a": round((mb["rejection_rate"] - ma["rejection_rate"]) * 100.0, 2),
            "group_b_with_fallback": round(mfb["rejection_rate"] * 100.0, 2),
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Accuracy on Accepted (%)",
            "group_a_baseline": round(ma["accuracy_on_accepted"] * 100.0, 2),
            "group_b_foliage_roi": round(mb["accuracy_on_accepted"] * 100.0, 2),
            "delta_b_minus_a": round((mb["accuracy_on_accepted"] - ma["accuracy_on_accepted"]) * 100.0, 2),
            "group_b_with_fallback": round(mfb["accuracy_on_accepted"] * 100.0, 2),
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Overall Exact Accuracy (% of all images)",
            "group_a_baseline": round(ma["overall_exact_accuracy"] * 100.0, 2),
            "group_b_foliage_roi": round(mb["overall_exact_accuracy"] * 100.0, 2),
            "delta_b_minus_a": round((mb["overall_exact_accuracy"] - ma["overall_exact_accuracy"]) * 100.0, 2),
            "group_b_with_fallback": round(mfb["overall_exact_accuracy"] * 100.0, 2),
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Healthy vs Diseased Binary Acc on Accepted (%)",
            "group_a_baseline": round(ma["binary_healthy_diseased_acc_on_accepted"] * 100.0, 2),
            "group_b_foliage_roi": round(mb["binary_healthy_diseased_acc_on_accepted"] * 100.0, 2),
            "delta_b_minus_a": round((mb["binary_healthy_diseased_acc_on_accepted"] - ma["binary_healthy_diseased_acc_on_accepted"]) * 100.0, 2),
            "group_b_with_fallback": round(mfb["binary_healthy_diseased_acc_on_accepted"] * 100.0, 2),
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "High-Confidence Misclassifications (Conf >= 0.80)",
            "group_a_baseline": ma["high_conf_incorrect_count"],
            "group_b_foliage_roi": mb["high_conf_incorrect_count"],
            "delta_b_minus_a": mb["high_conf_incorrect_count"] - ma["high_conf_incorrect_count"],
            "group_b_with_fallback": mfb["high_conf_incorrect_count"],
        })
        comp_rows.append({
            "dataset": dname,
            "metric": "Mean Inference Time per Image (ms)",
            "group_a_baseline": ma["mean_inference_time_ms"],
            "group_b_foliage_roi": mb["mean_inference_time_ms"],
            "delta_b_minus_a": round(mb["mean_inference_time_ms"] - ma["mean_inference_time_ms"], 2),
            "group_b_with_fallback": "N/A",
        })

    metrics_comp_df = pd.DataFrame(comp_rows)
    metrics_comp_path = EXP_DIR / "metrics_comparison.csv"
    metrics_comp_df.to_csv(metrics_comp_path, index=False)
    logger.info("Saved metrics comparison to %s", metrics_comp_path)

    # 5. Confusion matrices
    pv_cm_a = build_confusion_matrix(pv_results_df, ms.class_names, "group_a")
    pv_cm_b = build_confusion_matrix(pv_results_df, ms.class_names, "group_b")
    pv_cm_path = EXP_DIR / "plantvillage_confusion_matrix.csv"
    pv_cm_b.to_csv(pv_cm_path)
    logger.info("Saved PlantVillage confusion matrix to %s", pv_cm_path)

    pd_cm_a = build_confusion_matrix(pd_results_df, ms.class_names, "group_a")
    pd_cm_b = build_confusion_matrix(pd_results_df, ms.class_names, "group_b")
    pd_cm_path = EXP_DIR / "plantdoc_confusion_matrix.csv"
    pd_cm_b.to_csv(pd_cm_path)
    logger.info("Saved PlantDoc confusion matrix to %s", pd_cm_path)

    # 6. Per-class metrics
    per_class_df = compute_per_class_metrics(all_results, ms.class_names)
    per_class_path = EXP_DIR / "per_class_metrics.csv"
    per_class_df.to_csv(per_class_path, index=False)
    logger.info("Saved per-class metrics to %s", per_class_path)

    # 7. ROI failure analysis
    roi_failures = all_results[all_results["roi_success"] == False]
    roi_fail_cols = ["dataset", "image_filename", "canonical_class", "orig_w", "orig_h", "roi_failure_reason", "leaf_val_status"]
    roi_fail_df = roi_failures[roi_fail_cols]
    roi_fail_path = EXP_DIR / "roi_failure_analysis.csv"
    roi_fail_df.to_csv(roi_fail_path, index=False)
    logger.info("Saved ROI failure analysis (%d cases) to %s", len(roi_fail_df), roi_fail_path)

    # 8. Generate Representative Visual Comparisons (Directive Section 4)
    logger.info("Generating representative visual comparison panels...")
    # Select key representative images across different pathological categories:
    categories_to_find = [
        # Brown lesions
        ("brown_potato_early_blight", lambda r: "potato__early_blight" in r["canonical_class"]),
        ("brown_tomato_early_blight", lambda r: "tomato__early_blight" in r["canonical_class"]),
        # Yellow leaves / chlorosis
        ("yellow_tomato_yellow_curl", lambda r: "tomato_yellow_leaf_curl" in r["canonical_class"]),
        ("yellow_apple_rust", lambda r: "apple__cedar_apple_rust" in r["canonical_class"]),
        # Black / dark necrosis
        ("black_grape_black_rot", lambda r: "grape__black_rot" in r["canonical_class"]),
        ("black_potato_late_blight", lambda r: "potato__late_blight" in r["canonical_class"]),
        # Leaf margins and damaged edges
        ("margin_corn_leaf_blight", lambda r: "corn__northern_leaf_blight" in r["canonical_class"]),
        # Mixed green and diseased regions
        ("mixed_bell_pepper_bacterial_spot", lambda r: "pepper_bell__bacterial_spot" in r["canonical_class"]),
        # Multiple overlapping leaves
        ("multiple_leaves_tomato_septoria", lambda r: "tomato__septoria_leaf_spot" in r["canonical_class"]),
        # Excessive background in wide field shot
        ("excessive_background_wide_shot", lambda r: r["crop_area_fraction"] < 0.35 and r["roi_success"] == True),
        # Healthy leaves
        ("healthy_tomato_leaf", lambda r: r["canonical_class"] == "tomato__healthy"),
        ("healthy_apple_leaf", lambda r: r["canonical_class"] == "apple__healthy"),
        # Cases where ROI improved prediction (A incorrect, B correct)
        ("improved_by_roi", lambda r: (r["group_a_correct"] == False) and (r["group_b_correct"] == True)),
        # Cases where ROI degraded prediction (A correct, B incorrect)
        ("degraded_by_roi", lambda r: (r["group_a_correct"] == True) and (r["group_b_correct"] == False)),
        # Cases where ROI failed
        ("roi_extraction_failed_sample", lambda r: r["roi_success"] == False),
    ]

    for cat_name, cond in categories_to_find:
        # Check in PlantDoc first, then PlantVillage
        matches = pd_results_df[pd_results_df.apply(cond, axis=1)]
        if matches.empty:
            matches = pv_results_df[pv_results_df.apply(cond, axis=1)]

        if not matches.empty:
            sample_row = matches.iloc[0]
            s_path = Path(sample_row["image_path"])
            with Image.open(s_path) as s_pil:
                s_pil = s_pil.convert("RGB")
                _, s_crop, s_box, _, _ = extract_foliage_roi(s_pil)
                title = f"{cat_name.upper()}: {sample_row['canonical_class']} | A: {sample_row['group_a_status']} ({sample_row['group_a_pred_class']}) | B: {sample_row['group_b_status']} ({sample_row['group_b_pred_class']})"
                out_img = VISUAL_DIR / f"{cat_name}.png"
                create_visual_comparison_grid(s_pil, s_box, s_crop, out_img, title_text=title)
                logger.info("Generated visual panel: %s", out_img)

    logger.info("FG-ROI-EXPERIMENT-001 run completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

