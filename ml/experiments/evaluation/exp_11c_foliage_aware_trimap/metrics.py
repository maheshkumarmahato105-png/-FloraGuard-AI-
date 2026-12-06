"""
Exp-11C: Metrics & Topology Computation Module
Governing Framework: Frozen Revision 005 Section 8 & Section 9.

Strict Scientific Safeguards:
- Metrics evaluated strictly at Native Resolution where specified.
- PAR evaluated on the cleaned native binary mask against the 1-pixel frame.
- Lesion Retention Rate evaluated on Sample 3 necrotic core.
- Sampled Background FPR evaluated on verified background core ROIs.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2


def compute_topology_metrics(mask: np.ndarray, h: int, w: int) -> Dict[str, Any]:
    """
    Computes topological and morphological metrics for a binary mask under (8, 4) connectivity.
    """
    total_pixels = h * w
    fg_sum = int(np.sum(mask > 0))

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
            "components_ge_100": 0,
        }

    coverage_pct = round((fg_sum / float(total_pixels)) * 100.0, 4)

    # Foreground 8-connectivity
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + int(np.argmax(areas))
        largest_area = int(areas[largest_label - 1])
        lcc_ratio = round(largest_area / float(max(1, fg_sum)), 4)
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

    border_pixels = np.concatenate([
        bg_labels[0, :],
        bg_labels[-1, :],
        bg_labels[:, 0],
        bg_labels[:, -1]
    ])
    ext_labels = set(np.unique(border_pixels))
    ext_labels.discard(0)

    hole_count = 0
    hole_area_sum = 0
    for lbl in range(1, num_bg_labels):
        if lbl not in ext_labels:
            hole_count += 1
            hole_area_sum += int(bg_stats[lbl, cv2.CC_STAT_AREA])

    hole_ratio = round(hole_area_sum / float(max(1, largest_area)), 4)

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
        "components_ge_100": components_ge_100,
    }


def compute_perimeter_attachment_ratio(mask_native: np.ndarray) -> float:
    """
    Computes Perimeter Attachment Ratio (PAR) strictly per Revision 005 Section 8:
      PAR = |∂M ∩ ∂Ω| / |∂M|
    where ∂M is the set of foreground pixels having at least one 4-neighbor in background
    or lying on the image border ∂Ω.
    """
    h, w = mask_native.shape[:2]
    fg = (mask_native > 0).astype(np.uint8)
    fg_count = int(np.sum(fg))

    if fg_count == 0:
        return 0.0

    # Boundary ∂M: foreground pixels with at least one 4-neighbor in background
    b4 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    eroded_fg = cv2.erode(fg, b4, iterations=1)
    boundary_m = (fg == 1) & (eroded_fg == 0)

    total_boundary_px = int(np.sum(boundary_m))
    if total_boundary_px == 0:
        return 0.0

    # 1-pixel canvas border ∂Ω
    border_omega = np.zeros((h, w), dtype=bool)
    border_omega[0, :] = True
    border_omega[-1, :] = True
    border_omega[:, 0] = True
    border_omega[:, -1] = True

    attachment_px = int(np.sum(boundary_m & border_omega))
    par = attachment_px / float(total_boundary_px)
    return round(par, 4)


def compute_evaluation_metrics(
    m_cleaned_native: np.ndarray,
    l_core_native: Optional[np.ndarray] = None,
    l_penumbra_native: Optional[np.ndarray] = None,
    b_core_native: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Computes formal Exp-11C evaluation metrics on native arrays:
      - LR_core (target >= 0.85)
      - LR_inclusive (informational)
      - SB_FPR (gate <= 0.05 for Samples 1 & 3; micro-probe for Sample 2)
      - PAR (perimeter attachment ratio)
      - Coverage
    """
    h, w = m_cleaned_native.shape[:2]
    canvas_pixels = h * w
    fg = m_cleaned_native > 0
    fg_area = int(np.sum(fg))

    metrics: Dict[str, Any] = {
        "coverage": round(fg_area / float(canvas_pixels), 4),
        "par": compute_perimeter_attachment_ratio(m_cleaned_native),
    }

    # Lesion Retention Rate
    if l_core_native is not None:
        core_mask = l_core_native > 0
        core_total = int(np.sum(core_mask))
        if core_total > 0:
            core_overlap = int(np.sum(fg & core_mask))
            metrics["lr_core"] = round(core_overlap / float(core_total), 4)
            metrics["lr_core_retained_pixels"] = core_overlap
            metrics["lr_core_total_pixels"] = core_total

        if l_penumbra_native is not None:
            inclusive_mask = core_mask | (l_penumbra_native > 0)
            inclusive_total = int(np.sum(inclusive_mask))
            if inclusive_total > 0:
                inclusive_overlap = int(np.sum(fg & inclusive_mask))
                metrics["lr_inclusive"] = round(inclusive_overlap / float(inclusive_total), 4)

    # Sampled Background False-Positive Rate
    if b_core_native is not None:
        bg_mask = b_core_native > 0
        bg_total = int(np.sum(bg_mask))
        if bg_total > 0:
            bg_leakage = int(np.sum(fg & bg_mask))
            metrics["sb_fpr"] = round(bg_leakage / float(bg_total), 4)
            metrics["sb_fpr_leakage_pixels"] = bg_leakage
            metrics["sb_fpr_total_pixels"] = bg_total

    return metrics
