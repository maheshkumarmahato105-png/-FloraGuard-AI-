"""
Exp-11C: Digital Topology & Post-Processing Module
Governing Framework: Frozen Revision 005 Section 6 & Addendum 003 Section 1 & Section 4.

Strict Scientific Safeguards:
- Complementary (8, 4) digital topology: foreground 8-connected, background/holes 4-connected.
- Removal of redundant enclosure tautology: rho_enclosure >= 0.85 eliminated because enc(H_j) == 1.0 identically.
- Qualifying hole criterion: individual area |H_j| <= 0.10 * |C_LCC| and detached from outer frame.
- Deterministic diagnostic hole lists: detected_hole_areas_list and qualifying_hole_areas_list sorted descending.
- Division-by-zero protection: if |C_LCC| == 0, infilled_to_lcc_ratio is None (null), flag STRUCTURAL_FAILURE_EMPTY_LCC.
- Substantial secondary components (>= 100 px) are preserved immutably.
"""

from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import cv2

from .constants import (
    HOLE_MAX_LCC_AREA_RATIO,
    NOISE_REMOVAL_MIN_AREA_PX,
    NOISE_REMOVAL_MAX_FRAC_OF_TOTAL,
    FEASIBILITY_COVERAGE_MIN,
    FEASIBILITY_COVERAGE_MAX,
    FLAG_CENTROID_DIST_NORM_MAX,
    FLAG_FRAGMENTED_LCC_RATIO_MIN,
    FLAG_HOLE_RATIO_MAX,
    HALT_STRUCTURAL_FAILURE_EMPTY_LCC,
)


class TopologyPostProcessor:
    """
    Implements digital topology post-processing under complementary (8, 4) connectivity.
    """

    @staticmethod
    def apply_bounded_hole_infilling(
        m_raw_work: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Infill qualifying interior holes strictly per Addendum 003 Section 1.
        Returns: (m_infilled_work, hole_diagnostics)
        """
        h_work, w_work = m_raw_work.shape[:2]
        fg_mask = (m_raw_work > 0).astype(np.uint8)

        diag: Dict[str, Any] = {
            "lcc_area": 0,
            "num_holes_detected": 0,
            "num_holes_qualifying": 0,
            "num_holes_infilled": 0,
            "detected_hole_areas_list": [],
            "qualifying_hole_areas_list": [],
            "infilled_pixels_sum": 0,
            "infilled_to_lcc_ratio": None,
            "border_bg_excluded": 0,
            "empty_lcc_flag": False,
        }

        # 1. Largest Connected Component (8-connectivity)
        num_fg_labels, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)

        if num_fg_labels <= 1:
            # Empty LCC Handling (Addendum 003 Section 4)
            diag["empty_lcc_flag"] = True
            diag["infilled_to_lcc_ratio"] = None
            return fg_mask, diag

        areas = fg_stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + int(np.argmax(areas))
        lcc_area = int(areas[largest_label - 1])
        diag["lcc_area"] = lcc_area

        if lcc_area == 0:
            diag["empty_lcc_flag"] = True
            diag["infilled_to_lcc_ratio"] = None
            return fg_mask, diag

        # 2. Background Components (4-connectivity)
        bg_mask = (fg_mask == 0).astype(np.uint8)
        num_bg_labels, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_mask, connectivity=4)

        # Exterior 1-pixel Canvas Border
        border_pixels = np.concatenate([
            bg_labels[0, :],
            bg_labels[-1, :],
            bg_labels[:, 0],
            bg_labels[:, -1]
        ])
        ext_labels = set(np.unique(border_pixels))
        ext_labels.discard(0)  # 0 is foreground in bg_labels
        diag["border_bg_excluded"] = len(ext_labels)

        detected_areas: List[int] = []
        qualifying_areas: List[int] = []
        qualifying_labels: List[int] = []

        max_qualifying_area = HOLE_MAX_LCC_AREA_RATIO * float(lcc_area)

        for lbl in range(1, num_bg_labels):
            if lbl in ext_labels:
                continue  # External border-connected background, strictly excluded

            hole_area = int(bg_stats[lbl, cv2.CC_STAT_AREA])
            detected_areas.append(hole_area)

            # Qualifying criterion: |H_j| <= 0.10 * |C_LCC|
            if hole_area <= max_qualifying_area:
                qualifying_areas.append(hole_area)
                qualifying_labels.append(lbl)

        # Sort areas descending (Addendum 003 Section 1 Point 4)
        detected_areas.sort(reverse=True)
        qualifying_areas.sort(reverse=True)

        diag["num_holes_detected"] = len(detected_areas)
        diag["num_holes_qualifying"] = len(qualifying_areas)
        diag["num_holes_infilled"] = len(qualifying_areas)
        diag["detected_hole_areas_list"] = detected_areas
        diag["qualifying_hole_areas_list"] = qualifying_areas

        infilled_sum = sum(qualifying_areas)
        diag["infilled_pixels_sum"] = infilled_sum

        if lcc_area > 0:
            diag["infilled_to_lcc_ratio"] = round(infilled_sum / float(lcc_area), 4)
        else:
            diag["infilled_to_lcc_ratio"] = None

        # Execute Infilling
        infilled_mask = fg_mask.copy()
        for lbl in qualifying_labels:
            infilled_mask[bg_labels == lbl] = 1

        return infilled_mask, diag

    @staticmethod
    def cleanup_small_noise(
        m_infilled_work: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Removes disconnected small noise: Area(C_i) < 100 px AND Area(C_i) / Total_FG < 0.01.
        Substantial secondary components (Area >= 100 px) are preserved immutably.
        """
        cleaned_mask = m_infilled_work.copy()
        total_fg = int(np.sum(cleaned_mask > 0))

        diag = {
            "initial_fg_pixels": total_fg,
            "removed_noise_components": 0,
            "removed_noise_pixels": 0,
            "preserved_substantial_secondary": 0,
            "final_fg_pixels": total_fg,
        }

        if total_fg == 0:
            return cleaned_mask, diag

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)
        if num_labels <= 1:
            return cleaned_mask, diag

        removed_comp = 0
        removed_px = 0
        preserved_sec = 0

        # Find largest component
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))

        for lbl in range(1, num_labels):
            area_k = int(stats[lbl, cv2.CC_STAT_AREA])
            if lbl == largest_idx:
                continue

            if area_k >= NOISE_REMOVAL_MIN_AREA_PX:
                preserved_sec += 1
            else:
                frac = area_k / float(max(1, total_fg))
                if frac < NOISE_REMOVAL_MAX_FRAC_OF_TOTAL:
                    cleaned_mask[labels == lbl] = 0
                    removed_comp += 1
                    removed_px += area_k

        diag["removed_noise_components"] = removed_comp
        diag["removed_noise_pixels"] = removed_px
        diag["preserved_substantial_secondary"] = preserved_sec
        diag["final_fg_pixels"] = int(np.sum(cleaned_mask > 0))

        return cleaned_mask, diag

    @staticmethod
    def screen_mask_structure(
        metrics: Dict[str, Any],
        h: int,
        w: int
    ) -> Tuple[bool, str, List[str]]:
        """
        Evaluates hard feasibility rejection gates and flags informational observations.
        Hard Gates:
          - Non-empty foreground
          - Coverage in [2.0%, 80.0%]
        Informational Flags:
          - FLAG_OFF_CENTER
          - FLAG_FRAGMENTED_COMPONENTS
          - FLAG_INTERIOR_HOLES
          - FLAG_SUBSTANTIAL_SECONDARY_COMPONENTS
        """
        flags: List[str] = []

        # Hard Gates
        if metrics.get("fg_area", 0) == 0:
            return False, HALT_STRUCTURAL_FAILURE_EMPTY_LCC, flags

        cov = metrics.get("coverage_pct", 0.0) / 100.0
        if cov < FEASIBILITY_COVERAGE_MIN:
            return False, "COVERAGE_TOO_LOW (<2.0%)", flags
        if cov > FEASIBILITY_COVERAGE_MAX:
            return False, "COVERAGE_TOO_HIGH (>80.0%)", flags

        # Informational Flags
        if metrics.get("centroid_dist_norm", 0.0) > FLAG_CENTROID_DIST_NORM_MAX:
            flags.append("FLAG_OFF_CENTER")
        if metrics.get("lcc_ratio", 1.0) < FLAG_FRAGMENTED_LCC_RATIO_MIN:
            flags.append("FLAG_FRAGMENTED_COMPONENTS")
        if metrics.get("hole_ratio", 0.0) > FLAG_HOLE_RATIO_MAX:
            flags.append("FLAG_INTERIOR_HOLES")
        if metrics.get("components_ge_100", 0) > 1:
            flags.append("FLAG_SUBSTANTIAL_SECONDARY_COMPONENTS")

        return True, "PASS", flags
