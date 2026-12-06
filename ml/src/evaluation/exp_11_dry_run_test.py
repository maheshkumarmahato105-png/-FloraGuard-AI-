"""
Exp-11 Three-Image Algorithmic Dry-Run Test Script (Stage 1B Revised Specification)
Location: ml/src/evaluation/exp_11_dry_run_test.py
Output Directory: ml/experiments/evaluation/exp_11_dry_run_test/

Scope: STRICTLY LIMITED to 3 representative PlantDoc test samples.
Methodology: Complementary (8, 4) digital topology, structural envelope prior,
bounded candidate hole infilling, preservation of substantial secondary components (>=100 px),
dual-mask reporting (M_raw_cut vs M_cleaned), and standardized 6-panel comparison tiles.

Strict Prohibitions:
Zero model inference. Zero PyTorch loading. Zero checkpoint access. Zero dataset modifications.
"""

import os
import json
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# 1. TOPOLOGY & METRICS HELPER FUNCTIONS (Complementary (8, 4) Digital Topology)
# ==============================================================================

def compute_topology_metrics(mask, h, w):
    """
    Computes topological and morphological metrics for a binary mask under (8, 4) connectivity:
      - Foreground: 8-connectivity (S_8)
      - Background & Holes: 4-connectivity (S_4)
    """
    total_pixels = h * w
    fg_sum = int(np.sum(mask == 1))
    
    if fg_sum == 0:
        return {
            "fg_area": 0,
            "coverage_pct": 0.0,
            "num_components": 0,
            "largest_area": 0,
            "lcc_ratio": 0.0,
            "centroid": (w / 2.0, h / 2.0),
            "centroid_dist_norm": 0.0,
            "num_holes": 0,
            "hole_area_sum": 0,
            "hole_ratio": 0.0,
            "components_ge_100": 0
        }
        
    coverage_pct = round((fg_sum / total_pixels) * 100.0, 2)
    
    # Foreground 8-connectivity
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + int(np.argmax(areas))
        largest_area = int(areas[largest_label - 1])
        lcc_ratio = round(largest_area / max(1, fg_sum), 4)
        cx, cy = centroids[largest_label]
        components_ge_100 = int(np.sum(areas >= 100))
    else:
        largest_area = 0
        lcc_ratio = 0.0
        cx, cy = w / 2.0, h / 2.0
        components_ge_100 = 0
        
    diag = np.sqrt(w**2 + h**2)
    centroid_dist_norm = round(np.sqrt((cx - w / 2.0)**2 + (cy - h / 2.0)**2) / max(1e-6, diag), 4)
    
    # Background 4-connectivity and interior holes
    bg_mask = (mask == 0).astype(np.uint8)
    num_bg_labels, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_mask, connectivity=4)
    
    # Exterior background frame (4-connected to perimeter)
    border_pixels = np.concatenate([
        bg_labels[0, :],
        bg_labels[-1, :],
        bg_labels[:, 0],
        bg_labels[:, -1]
    ])
    ext_labels = set(np.unique(border_pixels))
    
    hole_count = 0
    hole_area_sum = 0
    for lbl in range(1, num_bg_labels):
        if lbl not in ext_labels:
            hole_count += 1
            hole_area_sum += int(bg_stats[lbl, cv2.CC_STAT_AREA])
            
    hole_ratio = round(hole_area_sum / max(1, largest_area), 4)
    
    return {
        "fg_area": fg_sum,
        "coverage_pct": coverage_pct,
        "num_components": max(0, num_labels - 1),
        "largest_area": largest_area,
        "lcc_ratio": lcc_ratio,
        "centroid": (round(float(cx), 2), round(float(cy), 2)),
        "centroid_dist_norm": centroid_dist_norm,
        "num_holes": hole_count,
        "hole_area_sum": hole_area_sum,
        "hole_ratio": hole_ratio,
        "components_ge_100": components_ge_100
    }

def apply_bounded_hole_infilling(mask_work, h_work, w_work):
    """
    Evaluates candidate interior background holes under (8, 4) digital topology.
    Strict Infilling Criteria:
      1. Hole does not touch the perimeter frame (strictly interior).
      2. Hole area <= 0.10 * LCC area.
      3. Boundary enclosure ratio rho_enclosure >= 0.85 with the LCC.
    """
    fg_mask = mask_work.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels <= 1:
        return fg_mask, 0, 0
        
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    lcc_mask = (labels == largest_label).astype(np.uint8)
    lcc_area = int(areas[largest_label - 1])
    
    bg_mask = (fg_mask == 0).astype(np.uint8)
    num_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_mask, connectivity=4)
    
    border_pixels = np.concatenate([
        bg_labels[0, :], bg_labels[-1, :],
        bg_labels[:, 0], bg_labels[:, -1]
    ])
    ext_labels = set(np.unique(border_pixels))
    
    b4 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    
    infilled_holes_count = 0
    infilled_pixels_sum = 0
    
    for lbl in range(1, num_bg):
        if lbl in ext_labels:
            continue  # Exterior background, never infilled
            
        hole_area = int(bg_stats[lbl, cv2.CC_STAT_AREA])
        hole_k = (bg_labels == lbl).astype(np.uint8)
        
        # Area bound: Area <= 0.10 * LCC area
        if hole_area > 0.10 * lcc_area:
            continue
            
        # Outer boundary of hole: (H_k (+) B4) \ H_k
        dilated_hole = cv2.dilate(hole_k, b4, iterations=1)
        ext_boundary = (dilated_hole == 1) & (hole_k == 0)
        total_boundary_px = int(np.sum(ext_boundary))
        
        if total_boundary_px == 0:
            continue
            
        # Contact with LCC: ext_boundary & LCC
        lcc_contact_px = int(np.sum(ext_boundary & (lcc_mask == 1)))
        rho_enclosure = lcc_contact_px / float(total_boundary_px)
        
        # Enclosure ratio >= 0.85
        if rho_enclosure >= 0.85:
            fg_mask[hole_k == 1] = 1
            infilled_holes_count += 1
            infilled_pixels_sum += hole_area
            
    return fg_mask, infilled_holes_count, infilled_pixels_sum

def cleanup_small_noise(mask_work):
    """
    Removes small disconnected noise fragments:
      Area(C_i) < 100 px AND Area(C_i) / Total_FG < 0.01.
    SUBSTANTIAL SECONDARY COMPONENTS (Area >= 100 px) ARE PRESERVED IMMUTABLY.
    """
    cleaned_mask = mask_work.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)
    if num_labels <= 1:
        return cleaned_mask, 0
        
    total_fg = int(np.sum(cleaned_mask == 1))
    removed_noise_count = 0
    
    for lbl in range(1, num_labels):
        comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Small-noise threshold: Area < 100 AND Area / Total_FG < 0.01
        if comp_area < 100 and (comp_area / max(1, total_fg)) < 0.01:
            cleaned_mask[labels == lbl] = 0
            removed_noise_count += 1
            
    return cleaned_mask, removed_noise_count

def screen_mask_structure(metrics, h, w):
    """
    Evaluates hard rejection gates and generates informational inspection flags.
    Hard Rejection Gates:
      - Non-empty foreground
      - Coverage: 2.0% <= Cov <= 80.0%
    Informational Inspection Flags (Do NOT auto-reject):
      - FLAG_OFF_CENTER: centroid_dist_norm > 0.35
      - FLAG_FRAGMENTED_COMPONENTS: lcc_ratio < 0.70
      - FLAG_INTERIOR_HOLES: hole_ratio > 0.05
      - FLAG_SUBSTANTIAL_SECONDARY_COMPONENTS: components_ge_100 > 1
    """
    flags = []
    
    # Hard Gates
    if metrics["fg_area"] == 0:
        return False, "EMPTY_FOREGROUND", flags
    if metrics["coverage_pct"] < 2.0:
        return False, "COVERAGE_TOO_LOW (<2.0%)", flags
    if metrics["coverage_pct"] > 80.0:
        return False, "COVERAGE_TOO_HIGH (>80.0%)", flags
        
    # Informational Flags
    if metrics["centroid_dist_norm"] > 0.35:
        flags.append("FLAG_OFF_CENTER")
    if metrics["lcc_ratio"] < 0.70:
        flags.append("FLAG_FRAGMENTED_COMPONENTS")
    if metrics["hole_ratio"] > 0.05:
        flags.append("FLAG_INTERIOR_HOLES")
    if metrics["components_ge_100"] > 1:
        flags.append("FLAG_SUBSTANTIAL_SECONDARY_COMPONENTS")
        
    return True, "STRUCTURALLY_FEASIBLE", flags

# ==============================================================================
# 2. SEGMENTATION ENGINES: BASELINE VS. REVISED
# ==============================================================================

def run_baseline_segmentation(img_work_bgr, exg_fg, h_work, w_work):
    """Executes the exact unrevised baseline dry-run segmentation pipeline."""
    trimap = np.full((h_work, w_work), cv2.GC_PR_BGD, dtype=np.uint8)
    trimap[exg_fg == 1] = cv2.GC_PR_FGD
    
    m = max(2, int(round(0.05 * min(w_work, h_work))))
    trimap[:m, :] = cv2.GC_BGD
    trimap[-m:, :] = cv2.GC_BGD
    trimap[:, :m] = cv2.GC_BGD
    trimap[:, -m:] = cv2.GC_BGD
    
    central_mask = np.zeros((h_work, w_work), dtype=np.uint8)
    cx0, cx1 = int(0.15 * w_work), int(0.85 * w_work)
    cy0, cy1 = int(0.15 * h_work), int(0.85 * h_work)
    central_mask[cy0:cy1, cx0:cx1] = 1
    
    central_exg = exg_fg & central_mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(central_exg, connectivity=8)
    
    fg_seed_count = 0
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_comp = (labels == largest_label).astype(np.uint8)
        kernel_size = max(3, int(round(0.025 * min(w_work, h_work))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded_core = cv2.erode(largest_comp, kernel, iterations=1)
        if np.sum(eroded_core) >= 50:
            trimap[eroded_core == 1] = cv2.GC_FGD
            fg_seed_count = int(np.sum(eroded_core))
        elif np.sum(largest_comp) >= 100:
            c_x, c_y = centroids[largest_label]
            c_x, c_y = int(round(c_x)), int(round(c_y))
            disk = np.zeros((h_work, w_work), dtype=np.uint8)
            cv2.circle(disk, (c_x, c_y), 3, 1, -1)
            trimap[disk == 1] = cv2.GC_FGD
            fg_seed_count = int(np.sum(disk))
            
    if fg_seed_count > 0:
        try:
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            cv2.grabCut(img_work_bgr, trimap, None, bgdModel, fgdModel, iterCount=5, mode=cv2.GC_INIT_WITH_MASK)
            mask_base = np.where((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            mask_base = exg_fg.copy()
    else:
        mask_base = exg_fg.copy()
        
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_base = cv2.morphologyEx(mask_base, cv2.MORPH_CLOSE, close_kernel)
    return mask_base

def run_revised_segmentation(img_work_bgr, exg_fg, h_work, w_work):
    """
    Executes the revised Stage 1B segmentation pipeline:
      - Structural envelope prior (r_env = 0.05 * min(W, H))
      - Multi-zone trimap (protects non-green interior lesion pixels)
      - Deterministic central ROI seed selection with fallback ladder
      - GrabCut 5 iterations with exception handling
      - Candidate bounded interior-hole infilling -> M_raw_cut
      - Preservation of substantial secondary components (>=100 px) -> M_cleaned
    """
    t0 = time.perf_counter()
    
    # 1. Morphological structural envelope prior
    r_env = max(5, int(round(0.05 * min(w_work, h_work))))
    b_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_env + 1, 2 * r_env + 1))
    envelope = cv2.morphologyEx(exg_fg, cv2.MORPH_CLOSE, b_env)
    
    # 2. Multi-zone trimap initialization
    trimap = np.full((h_work, w_work), cv2.GC_PR_BGD, dtype=np.uint8)
    trimap[envelope == 1] = cv2.GC_PR_FGD  # Non-green interior protected
    trimap[exg_fg == 1] = cv2.GC_PR_FGD    # Green vegetative tissue
    
    # Outer 5% perimeter margin -> Strict Definite Background
    m = max(2, int(round(0.05 * min(w_work, h_work))))
    trimap[:m, :] = cv2.GC_BGD
    trimap[-m:, :] = cv2.GC_BGD
    trimap[:, :m] = cv2.GC_BGD
    trimap[:, -m:] = cv2.GC_BGD
    
    # 3. Seed Strategy & Fallback Ladder
    cx0, cx1 = int(round(0.20 * w_work)), int(round(0.80 * w_work))
    cy0, cy1 = int(round(0.20 * h_work)), int(round(0.80 * h_work))
    roi_mask = np.zeros((h_work, w_work), dtype=np.uint8)
    roi_mask[cy0:cy1, cx0:cx1] = 1
    
    central_veg = exg_fg & roi_mask
    r_seed = max(2, int(round(0.025 * min(w_work, h_work))))
    b_seed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_seed + 1, 2 * r_seed + 1))
    
    fg_seed_count = 0
    provenance = "UNKNOWN"
    fallback_reason = "NONE"
    
    # Primary Seeding: Central ROI eroded core
    num_roi_labels, roi_labels, roi_stats, _ = cv2.connectedComponentsWithStats(central_veg, connectivity=8)
    if num_roi_labels > 1:
        largest_roi_lbl = 1 + int(np.argmax(roi_stats[1:, cv2.CC_STAT_AREA]))
        largest_roi_comp = (roi_labels == largest_roi_lbl).astype(np.uint8)
        eroded_roi_core = cv2.erode(largest_roi_comp, b_seed, iterations=1)
        if np.sum(eroded_roi_core) >= 50:
            trimap[eroded_roi_core == 1] = cv2.GC_FGD
            fg_seed_count = int(np.sum(eroded_roi_core))
            provenance = "GRABCUT_COMPLETED"
            
    # Fallback Level 1: Full-image vegetative component eroded core
    num_full_labels, full_labels, full_stats, full_centroids = cv2.connectedComponentsWithStats(exg_fg, connectivity=8)
    if fg_seed_count == 0 and num_full_labels > 1:
        largest_full_lbl = 1 + int(np.argmax(full_stats[1:, cv2.CC_STAT_AREA]))
        largest_full_comp = (full_labels == largest_full_lbl).astype(np.uint8)
        eroded_full_core = cv2.erode(largest_full_comp, b_seed, iterations=1)
        if np.sum(eroded_full_core) >= 50:
            trimap[eroded_full_core == 1] = cv2.GC_FGD
            fg_seed_count = int(np.sum(eroded_full_core))
            provenance = "FALLBACK_FULL_IMAGE_ERODED_CORE"
            fallback_reason = "INSUFFICIENT_CENTRAL_SEEDS_USED_FULL_IMAGE_ERODED_CORE"
            
    # Fallback Level 2: Centroid-seeded disk or distance-transform max
    if fg_seed_count == 0 and num_full_labels > 1 and int(np.max(full_stats[1:, cv2.CC_STAT_AREA])) >= 100:
        largest_full_lbl = 1 + int(np.argmax(full_stats[1:, cv2.CC_STAT_AREA]))
        largest_full_comp = (full_labels == largest_full_lbl).astype(np.uint8)
        c_x, c_y = full_centroids[largest_full_lbl]
        c_x, c_y = int(round(c_x)), int(round(c_y))
        
        if 0 <= c_y < h_work and 0 <= c_x < w_work and largest_full_comp[c_y, c_x] == 1:
            seed_pt = (c_x, c_y)
        else:
            dist_map = cv2.distanceTransform(largest_full_comp, cv2.DIST_L2, 5)
            _, _, _, max_loc = cv2.minMaxLoc(dist_map)
            seed_pt = max_loc
            
        seed_disk = np.zeros((h_work, w_work), dtype=np.uint8)
        cv2.circle(seed_disk, seed_pt, 5, 1, -1)
        trimap[seed_disk == 1] = cv2.GC_FGD
        fg_seed_count = int(np.sum(seed_disk))
        provenance = "FALLBACK_CENTROID_SEEDED"
        fallback_reason = "ERODED_CORE_EMPTY_USED_CENTROID_DISK_SEED"
        
    # Fallback Level 3 & Hard Failure
    if fg_seed_count == 0:
        if np.sum(exg_fg) >= 50:
            provenance = "FALLBACK_EXG_MORPHOLOGY"
            fallback_reason = "ALL_SEED_ATTEMPTS_FAILED_USING_EXG_MORPHOLOGY"
        else:
            provenance = "SEED_INITIALIZATION_FAILED"
            fallback_reason = "REJECT_EMPTY_FOREGROUND_LESS_THAN_50PX"
            
    # Trimap state counts
    bgd_count = int(np.sum(trimap == cv2.GC_BGD))
    fgd_count = int(np.sum(trimap == cv2.GC_FGD))
    pr_bgd_count = int(np.sum(trimap == cv2.GC_PR_BGD))
    pr_fgd_count = int(np.sum(trimap == cv2.GC_PR_FGD))
    total_trimap_px = h_work * w_work
    
    trimap_dist = {
        "GC_BGD_definite_bg_pct": round((bgd_count / total_trimap_px) * 100.0, 2),
        "GC_FGD_definite_fg_pct": round((fgd_count / total_trimap_px) * 100.0, 2),
        "GC_PR_BGD_probable_bg_pct": round((pr_bgd_count / total_trimap_px) * 100.0, 2),
        "GC_PR_FGD_probable_fg_pct": round((pr_fgd_count / total_trimap_px) * 100.0, 2),
        "definite_fg_seed_pixel_count": fg_seed_count
    }
    
    # 4. GrabCut Execution
    mask_work_raw = None
    if provenance in ["GRABCUT_COMPLETED", "FALLBACK_FULL_IMAGE_ERODED_CORE", "FALLBACK_CENTROID_SEEDED"]:
        try:
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            cv2.grabCut(img_work_bgr, trimap, None, bgdModel, fgdModel, iterCount=5, mode=cv2.GC_INIT_WITH_MASK)
            mask_work_raw = np.where((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
            
            if np.sum(mask_work_raw) == 0:
                provenance = "FALLBACK_EXG_MORPHOLOGY"
                fallback_reason = "GRABCUT_YIELDED_ZERO_FOREGROUND"
                close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask_work_raw = cv2.morphologyEx(exg_fg, cv2.MORPH_CLOSE, close_k)
        except Exception as e:
            provenance = "GRABCUT_EXCEPTION"
            fallback_reason = f"GRABCUT_RUNTIME_EXCEPTION: {str(e)}"
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_work_raw = cv2.morphologyEx(exg_fg, cv2.MORPH_CLOSE, close_k)
    elif provenance == "FALLBACK_EXG_MORPHOLOGY":
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_work_raw = cv2.morphologyEx(exg_fg, cv2.MORPH_CLOSE, close_k)
    else:
        mask_work_raw = np.zeros((h_work, w_work), dtype=np.uint8)
        
    execution_time_sec = time.perf_counter() - t0
    
    # 5. Candidate Bounded Interior-Hole Infilling
    mask_infilled, num_infilled, infilled_px = apply_bounded_hole_infilling(mask_work_raw, h_work, w_work)
    M_raw_cut = mask_infilled.copy()
    
    # 6. Cleanup Small Noise (preserving substantial secondary components >= 100 px)
    M_cleaned, removed_noise = cleanup_small_noise(M_raw_cut)
    
    return {
        "M_raw_cut": M_raw_cut,
        "M_cleaned": M_cleaned,
        "provenance": provenance,
        "fallback_reason": fallback_reason,
        "execution_time_sec": round(execution_time_sec, 4),
        "trimap_dist": trimap_dist,
        "num_infilled_holes": num_infilled,
        "infilled_pixels_sum": infilled_px,
        "removed_noise_components": removed_noise
    }

# ==============================================================================
# 3. SIX-PANEL AUDIT COMPARISON TILE CREATION
# ==============================================================================

def create_six_panel_comparison_tile(img_rgb, mask_base_native, mask_rev_native, tile_path, sample_title):
    """
    Constructs a standardized 6-panel audit comparison tile (3 rows x 2 columns):
      [Panel 1: Native Raw Image]        [Panel 2: Difference Map (ΔM)]
      [Panel 3: Baseline Binary Mask]    [Panel 4: Revised Binary Mask (M_cleaned)]
      [Panel 5: Baseline FG on Gray]     [Panel 6: Revised FG on Gray]
    """
    h_orig, w_orig = img_rgb.shape[:2]
    disp_w = 480
    disp_h = int(round(h_orig * (disp_w / float(w_orig))))
    
    # Resize components for display
    raw_disp = cv2.resize(img_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    base_disp = cv2.resize(mask_base_native, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    rev_disp = cv2.resize(mask_rev_native, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    
    # Neutral gray background: [124, 116, 104]
    neutral_bg = np.array([124, 116, 104], dtype=np.uint8)
    
    # Panel 1: Native Raw
    p1 = raw_disp.copy()
    
    # Panel 2: Difference Map (ΔM = M_revised - M_baseline)
    # Unchanged Foreground: White [255, 255, 255]
    # Infilled / Recovered: Cyan [0, 255, 255]
    # Pruned / Removed:     Magenta [255, 0, 255]
    # Background:           Black [0, 0, 0]
    p2 = np.zeros_like(raw_disp)
    unchanged = (rev_disp == 1) & (base_disp == 1)
    recovered = (rev_disp == 1) & (base_disp == 0)
    pruned = (rev_disp == 0) & (base_disp == 1)
    
    p2[unchanged] = [255, 255, 255]
    p2[recovered] = [0, 255, 255]
    p2[pruned] = [255, 0, 255]
    
    # Panel 3: Baseline Binary Mask
    p3 = np.stack([base_disp * 255] * 3, axis=-1)
    
    # Panel 4: Revised Binary Mask
    p4 = np.stack([rev_disp * 255] * 3, axis=-1)
    
    # Panel 5: Baseline Foreground on Neutral Gray
    p5 = np.full_like(raw_disp, neutral_bg)
    p5[base_disp == 1] = raw_disp[base_disp == 1]
    
    # Panel 6: Revised Foreground on Neutral Gray
    p6 = np.full_like(raw_disp, neutral_bg)
    p6[rev_disp == 1] = raw_disp[rev_disp == 1]
    
    # Header helper
    header_h = 32
    def add_header(img_np, text):
        pil_img = Image.fromarray(img_np)
        canvas = Image.new("RGB", (disp_w, disp_h + header_h), (30, 30, 30))
        canvas.paste(pil_img, (0, header_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), text, fill=(255, 255, 255))
        return np.array(canvas)
        
    p1_hdr = add_header(p1, "Panel 1: Native Raw Original")
    p2_hdr = add_header(p2, "Panel 2: Difference Map (Cyan=Infilled, Mag=Pruned)")
    p3_hdr = add_header(p3, "Panel 3: Baseline Binary Mask")
    p4_hdr = add_header(p4, "Panel 4: Revised Binary Mask (M_cleaned)")
    p5_hdr = add_header(p5, "Panel 5: Baseline FG on Gray (124, 116, 104)")
    p6_hdr = add_header(p6, "Panel 6: Revised FG on Gray (124, 116, 104)")
    
    # Stitch 3 rows x 2 columns
    row1 = np.hstack([p1_hdr, p2_hdr])
    row2 = np.hstack([p3_hdr, p4_hdr])
    row3 = np.hstack([p5_hdr, p6_hdr])
    tile = np.vstack([row1, row2, row3])
    
    # Super-title banner
    super_hdr_h = 44
    pil_tile = Image.fromarray(tile)
    final_canvas = Image.new("RGB", (tile.shape[1], tile.shape[0] + super_hdr_h), (15, 23, 42))
    final_canvas.paste(pil_tile, (0, super_hdr_h))
    draw_super = ImageDraw.Draw(final_canvas)
    draw_super.text((15, 12), sample_title, fill=(56, 189, 248))
    
    final_canvas.save(tile_path)
    print(f"Saved 6-panel comparison tile: {tile_path}")

# ==============================================================================
# 4. SAMPLE PROCESSING PIPELINE
# ==============================================================================

def process_sample(sample_id, sample_name, sample_path, out_dir):
    print("\n" + "=" * 75)
    print(f"Processing Sample: {sample_id} ({sample_name})")
    print(f"Source Path: {sample_path}")
    
    assert os.path.exists(sample_path), f"File not found: {sample_path}"
    
    # 1. Load native image
    img_bgr = cv2.imread(sample_path)
    assert img_bgr is not None, f"Failed to load image: {sample_path}"
    h_orig, w_orig = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    print(f"Native Dimensions: {w_orig} x {h_orig} px")
    
    # 2. Rescale to working resolution (max dimension 512)
    scale = 512.0 / max(h_orig, w_orig)
    w_work = max(16, int(round(w_orig * scale)))
    h_work = max(16, int(round(h_orig * scale)))
    img_work_bgr = cv2.resize(img_bgr, (w_work, h_work), interpolation=cv2.INTER_AREA)
    img_work_rgb = cv2.cvtColor(img_work_bgr, cv2.COLOR_BGR2RGB)
    
    print(f"Working Resolution: {w_work} x {h_work} px (Scale factor: {scale:.4f})")
    
    # 3. Compute Excess Green (ExG) and Otsu threshold
    r = img_work_rgb[:, :, 0].astype(float)
    g = img_work_rgb[:, :, 1].astype(float)
    b = img_work_rgb[:, :, 2].astype(float)
    exg = 2.0 * g - r - b
    
    pos_exg = exg[exg > 0]
    if len(pos_exg) > 100:
        val_norm = np.clip((pos_exg / (pos_exg.max() + 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        otsu_val, _ = cv2.threshold(val_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tau_otsu = float((otsu_val / 255.0) * pos_exg.max())
    else:
        tau_otsu = 0.0
        
    exg_fg = (exg > tau_otsu).astype(np.uint8)
    
    # 4. Run Baseline Segmentation (for comparison and difference mapping)
    mask_base_work = run_baseline_segmentation(img_work_bgr, exg_fg, h_work, w_work)
    metrics_base = compute_topology_metrics(mask_base_work, h_work, w_work)
    
    # 5. Run Revised Segmentation Pipeline
    revised_res = run_revised_segmentation(img_work_bgr, exg_fg, h_work, w_work)
    M_raw_cut = revised_res["M_raw_cut"]
    M_cleaned = revised_res["M_cleaned"]
    provenance = revised_res["provenance"]
    fallback_reason = revised_res["fallback_reason"]
    execution_time_sec = revised_res["execution_time_sec"]
    trimap_dist = revised_res["trimap_dist"]
    
    # 6. Dual-Mask Topological Metrics
    metrics_raw = compute_topology_metrics(M_raw_cut, h_work, w_work)
    metrics_cleaned = compute_topology_metrics(M_cleaned, h_work, w_work)
    
    # 7. Structural Validation Screening on M_cleaned
    is_feasible, structural_status, structural_flags = screen_mask_structure(metrics_cleaned, h_work, w_work)
    validation_status_str = structural_status
    if structural_flags:
        validation_status_str += f" [{', '.join(structural_flags)}]"
        
    print(f"Provenance: {provenance} (Fallback: {fallback_reason})")
    print(f"Structural Validation: {validation_status_str}")
    print(f"  Baseline Coverage: {metrics_base['coverage_pct']}% | Components: {metrics_base['num_components']} | LCC Ratio: {metrics_base['lcc_ratio']}")
    print(f"  Revised Raw Cut Coverage: {metrics_raw['coverage_pct']}% | Holes: {metrics_raw['num_holes']} | LCC Ratio: {metrics_raw['lcc_ratio']}")
    print(f"  Revised Cleaned Coverage: {metrics_cleaned['coverage_pct']}% | Components: {metrics_cleaned['num_components']} | LCC Ratio: {metrics_cleaned['lcc_ratio']}")
    
    # 8. Upsample to Native Resolution using cv2.INTER_NEAREST
    mask_base_native = cv2.resize(mask_base_work, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    mask_base_native = (mask_base_native > 0).astype(np.uint8)
    
    mask_rev_native = cv2.resize(M_cleaned, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    mask_rev_native = (mask_rev_native > 0).astype(np.uint8)
    
    assert mask_base_native.shape == (h_orig, w_orig)
    assert mask_rev_native.shape == (h_orig, w_orig)
    assert set(np.unique(mask_rev_native)).issubset({0, 1})
    
    # 9. Generate Standardized Six-Panel Comparison Tile
    tile_filename = f"{sample_id}_audit_comparison_tile.png"
    tile_path = os.path.join(out_dir, tile_filename)
    super_title = f"Exp-11 Revised Pilot | {sample_id} ({sample_name}) | Status: {validation_status_str}"
    create_six_panel_comparison_tile(img_rgb, mask_base_native, mask_rev_native, tile_path, super_title)
    
    return {
        "sample_id": sample_id,
        "sample_name": sample_name,
        "image_path": sample_path,
        "native_dimensions": f"{w_orig}x{h_orig}",
        "working_dimensions": f"{w_work}x{h_work}",
        "execution_time_sec": execution_time_sec,
        "provenance": provenance,
        "fallback_reason": fallback_reason,
        "trimap_distribution": trimap_dist,
        "infilling_metrics": {
            "num_infilled_holes": revised_res["num_infilled_holes"],
            "infilled_pixels_sum": revised_res["infilled_pixels_sum"]
        },
        "cleanup_metrics": {
            "removed_noise_components": revised_res["removed_noise_components"]
        },
        "is_feasible": is_feasible,
        "structural_status": structural_status,
        "structural_flags": structural_flags,
        "validation_status_str": validation_status_str,
        "metrics_baseline": metrics_base,
        "metrics_raw_cut": metrics_raw,
        "metrics_cleaned": metrics_cleaned,
        "tile_path": tile_path
    }

# ==============================================================================
# 5. PILOT RUNNER & AUDIT REPORT GENERATOR
# ==============================================================================

def run_dry_run():
    out_dir = "ml/experiments/evaluation/exp_11_dry_run_test"
    os.makedirs(out_dir, exist_ok=True)
    
    samples = [
        (
            "sample_01_healthy_green",
            "Apple Leaf (Single Green Leaf)",
            "ml/data/raw/plantdoc/PlantDoc-Dataset/test/Apple leaf/20180511_090912-14gtw8a-e1526047952754.jpg"
        ),
        (
            "sample_02_yellow_brown_lesions",
            "Corn Rust Leaf (Brown/Yellow Pustules)",
            "ml/data/raw/plantdoc/PlantDoc-Dataset/test/Corn rust leaf/0796.39maizerust.jpg"
        ),
        (
            "sample_03_difficult_field_image",
            "Tomato Late Blight (Complex Field Foliage)",
            "ml/data/raw/plantdoc/PlantDoc-Dataset/test/Tomato leaf late blight/110822-206-Tomato-blight.jpg"
        )
    ]
    
    results = []
    for sid, sname, spath in samples:
        res = process_sample(sid, sname, spath, out_dir)
        results.append(res)
        
    # Write JSON summary
    json_path = os.path.join(out_dir, "dry_run_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON summary: {json_path}")
    
    # Write Comprehensive Markdown Audit Report
    md_lines = [
        "# Exp-11 Revised Three-Image Pilot Audit Report (Stage 1B)",
        "",
        "- **Experiment ID:** `exp_11_dry_run_test` (Stage 1B Revised)",
        "- **Scope:** Algorithmic verification of complementary digital topology, structural envelope prior, candidate bounded hole infilling, secondary component preservation, and 6-panel audit comparison tiles.",
        "- **Model Interaction:** **Zero PyTorch imports, zero checkpoint reading, zero model inference.**",
        "",
        "---",
        "",
        "## 1. Summary of Dual-Mask Results",
        "",
        "| Sample ID | Provenance | Base Cov | Raw Cut Cov | Cleaned Cov | Raw LCC | Cleaned LCC | Infilled Holes | Flags | Structural Feasibility |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    ]
    
    for r in results:
        flags_str = ", ".join(r["structural_flags"]) if r["structural_flags"] else "NONE"
        md_lines.append(
            f"| `{r['sample_id']}` | `{r['provenance']}` | {r['metrics_baseline']['coverage_pct']}% | "
            f"{r['metrics_raw_cut']['coverage_pct']}% | {r['metrics_cleaned']['coverage_pct']}% | "
            f"{r['metrics_raw_cut']['lcc_ratio']} | {r['metrics_cleaned']['lcc_ratio']} | "
            f"{r['infilling_metrics']['num_infilled_holes']} | `{flags_str}` | **{r['structural_status']}** |"
        )
        
    md_lines.extend([
        "",
        "---",
        "",
        "## 2. Detailed Sample-by-Sample Metric Breakdown",
        ""
    ])
    
    for r in results:
        md_lines.extend([
            f"### {r['sample_id']}: {r['sample_name']}",
            f"- **Path:** `{r['image_path']}`",
            f"- **Native Dimensions:** {r['native_dimensions']} (Working: {r['working_dimensions']})",
            f"- **Execution Time:** {r['execution_time_sec']:.4f} seconds",
            f"- **Provenance:** `{r['provenance']}` (Fallback Reason: `{r['fallback_reason']}`)",
            f"- **Structural Status:** `{r['validation_status_str']}`",
            f"- **Trimap Distribution:** GC_BGD={r['trimap_distribution']['GC_BGD_definite_bg_pct']}%, GC_PR_BGD={r['trimap_distribution']['GC_PR_BGD_probable_bg_pct']}%, GC_PR_FGD={r['trimap_distribution']['GC_PR_FGD_probable_fg_pct']}%, GC_FGD={r['trimap_distribution']['GC_FGD_definite_fg_pct']}% ({r['trimap_distribution']['definite_fg_seed_pixel_count']} seeds)",
            f"- **Infilling & Cleanup Impact:** Infilled Holes = {r['infilling_metrics']['num_infilled_holes']} ({r['infilling_metrics']['infilled_pixels_sum']} px), Removed Noise Components = {r['cleanup_metrics']['removed_noise_components']}",
            f"- **Metric Progression (Baseline -> Raw Cut -> Cleaned):**",
            f"  - Coverage: {r['metrics_baseline']['coverage_pct']}% -> {r['metrics_raw_cut']['coverage_pct']}% -> {r['metrics_cleaned']['coverage_pct']}%",
            f"  - Connected Components: {r['metrics_baseline']['num_components']} -> {r['metrics_raw_cut']['num_components']} -> {r['metrics_cleaned']['num_components']}",
            f"  - LCC Ratio: {r['metrics_baseline']['lcc_ratio']} -> {r['metrics_raw_cut']['lcc_ratio']} -> {r['metrics_cleaned']['lcc_ratio']}",
            f"  - Hole Ratio: {r['metrics_baseline']['hole_ratio']} -> {r['metrics_raw_cut']['hole_ratio']} -> {r['metrics_cleaned']['hole_ratio']}",
            f"  - Centroid Offset (Norm): {r['metrics_baseline']['centroid_dist_norm']} -> {r['metrics_raw_cut']['centroid_dist_norm']} -> {r['metrics_cleaned']['centroid_dist_norm']}",
            f"- **6-Panel Comparison Tile:** [{os.path.basename(r['tile_path'])}]({r['tile_path']})",
            ""
        ])
        
    md_lines.extend([
        "---",
        "",
        "## 3. Human Review Instructions (Tri-State Rubric)",
        "",
        "Each 6-panel comparison tile must be evaluated across the six formal semantic dimensions:",
        "1. **Target-Leaf Completeness:** Is >= 90% of the visible primary leaf blade intact? (REJECT_INCOMPLETE_LEAF)",
        "2. **Diagnostic Lesion Preservation:** Are diagnostic lesions preserved without artificial punch-outs? (REJECT_LESION_EXCLUDED)",
        "3. **Background Leakage:** Is non-vegetative background <= 5% of foreground area? (REJECT_BACKGROUND_LEAKAGE)",
        "4. **Instance Isolation:** Does the primary leaf constitute >= 85% of foreground area? (REJECT_INSTANCE_BLEED)",
        "5. **Boundary Fidelity:** Are leaf margins clean without artificial staircasing/haloing? (REJECT_POOR_BOUNDARY)",
        "6. **Diagnostic Integrity:** Does the isolated leaf preserve key pathology? (REJECT_DIAGNOSTIC_LOSS)",
        "",
        "> [!IMPORTANT]",
        "> Any unresolved ambiguity must be recorded as `FLAG_UNCERTAIN` or rejected under `REJECT_UNRESOLVED_AMBIGUITY`. No sample may be forced to pass.",
        ""
    ])
    
    report_path = os.path.join(out_dir, "dry_run_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Saved Markdown audit report: {report_path}")

if __name__ == "__main__":
    run_dry_run()
