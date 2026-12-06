"""
Exp-11C: Seed Management Module (C1 Autonomous & C2 Human-Assisted)
Governing Framework: Frozen Revision 005 + Addenda 001, 002, and 003.

Strict Scientific Safeguards:
- Python round-to-nearest, ties-to-even applied universally.
- Strict data independence: Human-assisted seeds must not overlap evaluation B_core.
- Zero auto-modification rule: Invalid seeds halt immediately; no automatic resizing/redrawing.
- C1 Candidate seeds carry formal disclaimer that heuristics do not prove non-plant purity.
"""

from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import cv2

from .constants import (
    WORKING_MAX_DIMENSION,
    MIN_WORKING_DIMENSION,
    INTERPOLATION_MASK_RESAMPLING,
    C1_BORDER_FRAME_FRACTION,
    C1_TIER3_THRESHOLD,
    C1_EXG_MAX_THRESHOLD,
    C1_HSV_SATURATION_MAX,
    C1_MIN_DIST_FROM_FG_FRACTION,
    C1_MIN_COMPONENT_AREA_PX,
    C1_MIN_SEED_QUOTA_FLOOR_PX,
    C1_MIN_SEED_QUOTA_FRACTION,
    C1_MAX_SEED_DOMINANCE_FRACTION,
    C2_WORKING_SEED_MIN_PX,
    C2_WORKING_SEED_MAX_PX,
    C2_WORKING_CANVAS_MAX_FRACTION,
    C2_ALLOWED_COMPONENTS,
    FG_CENTRAL_X_MIN_FRAC,
    FG_CENTRAL_X_MAX_FRAC,
    FG_CENTRAL_Y_MIN_FRAC,
    FG_CENTRAL_Y_MAX_FRAC,
    FG_EROSION_KERNEL_FRACTION,
    FG_EROSION_KERNEL_MIN_SIZE,
    FG_PRIMARY_CORE_MIN_AREA_PX,
    FG_FALLBACK_DISK_RADIUS_PX,
    FG_FALLBACK_MIN_AREA_PX,
    HALT_TRIMAP_SAFE_BG_UNAVAILABLE,
    HALT_TRIMAP_BG_SEED_DOMINANCE,
    HALT_TRIMAP_INSUFFICIENT_FG_SEEDS,
    HALT_TRIMAP_SEED_COLLISION,
    HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS,
    HALT_SEED_CANVAS_FRACTION_EXCEEDED,
    HALT_SEED_TOPOLOGY_VIOLATION,
    HALT_EVALUATION_INVALID_SEED_CONTAMINATION,
    LABEL_HUMAN_ASSISTED,
    LABEL_AUTONOMOUS,
)


def deterministic_round(val: float) -> int:
    """Python standard round-to-nearest, ties-to-even conversion to int."""
    return int(round(val))


def compute_working_dimensions(orig_w: int, orig_h: int) -> Tuple[int, int, float]:
    """
    Computes working-resolution dimensions using the preregistered scaling policy:
      scale = 512.0 / max(H_orig, W_orig)
      W_work = max(16, round(W_orig * scale))
      H_work = max(16, round(H_orig * scale))
    """
    max_dim = float(max(orig_w, orig_h))
    scale = WORKING_MAX_DIMENSION / max_dim
    work_w = max(MIN_WORKING_DIMENSION, deterministic_round(orig_w * scale))
    work_h = max(MIN_WORKING_DIMENSION, deterministic_round(orig_h * scale))
    return work_w, work_h, scale


# ==============================================================================
# 1. FOREGROUND SEED GENERATOR (Revision 005 Section 5)
# ==============================================================================
class ForegroundSeedGenerator:
    """
    Generates deterministic foreground seeds strictly in Working Resolution.
    Pipeline:
      Central Box V_central -> Largest Component C_max -> Primary Erosion.
      If primary eroded core area < 50 px -> Distance Transform Peak + Disk(r=3) ∩ C_max.
    """

    @staticmethod
    def generate_foreground_seeds(
        otsu_veg_work: np.ndarray,
        work_w: int,
        work_h: int
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Generates binary foreground seed mask S_fg in working resolution.
        Returns: (s_fg_work, diagnostic_metadata) or (None, diagnostic_metadata) if halted.
        """
        diag: Dict[str, Any] = {
            "strategy": None,
            "c_max_area": 0,
            "primary_eroded_area": 0,
            "fallback_applied": False,
            "final_seed_pixels": 0,
            "halt_code": None,
        }

        # Central Bounding Box: [0.25 W, 0.75 W) x [0.25 H, 0.75 H)
        x1 = deterministic_round(FG_CENTRAL_X_MIN_FRAC * work_w)
        x2 = deterministic_round(FG_CENTRAL_X_MAX_FRAC * work_w)
        y1 = deterministic_round(FG_CENTRAL_Y_MIN_FRAC * work_h)
        y2 = deterministic_round(FG_CENTRAL_Y_MAX_FRAC * work_h)

        v_central = np.zeros_like(otsu_veg_work, dtype=np.uint8)
        v_central[y1:y2, x1:x2] = otsu_veg_work[y1:y2, x1:x2]

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(v_central, connectivity=8)
        if num_labels <= 1:
            diag["halt_code"] = HALT_TRIMAP_INSUFFICIENT_FG_SEEDS
            return None, diag

        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))
        c_max_area = int(areas[largest_idx - 1])
        diag["c_max_area"] = c_max_area

        c_max_mask = (labels == largest_idx).astype(np.uint8)

        # Primary Morphological Erosion (if c_max_area >= 50 px)
        if c_max_area >= FG_PRIMARY_CORE_MIN_AREA_PX:
            min_dim = min(work_w, work_h)
            k_size = max(FG_EROSION_KERNEL_MIN_SIZE, deterministic_round(FG_EROSION_KERNEL_FRACTION * min_dim))
            if k_size % 2 == 0:
                k_size += 1

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            eroded_core = cv2.erode(c_max_mask, kernel, iterations=1)
            eroded_sum = int(np.sum(eroded_core > 0))
            diag["primary_eroded_area"] = eroded_sum

            if eroded_sum >= FG_PRIMARY_CORE_MIN_AREA_PX:
                diag["strategy"] = "PRIMARY_MORPHOLOGICAL_EROSION"
                diag["final_seed_pixels"] = eroded_sum
                return eroded_core, diag

        # Component-Restricted Fallback: Distance Transform Peak + Disk(r=3) ∩ C_max
        diag["fallback_applied"] = True
        diag["strategy"] = "COMPONENT_RESTRICTED_DISK_FALLBACK"

        dist_map = cv2.distanceTransform(src=c_max_mask, distanceType=cv2.DIST_L2, maskSize=5)
        max_dist = float(np.max(dist_map))
        if max_dist <= 0.0:
            diag["halt_code"] = HALT_TRIMAP_INSUFFICIENT_FG_SEEDS
            return None, diag

        # Deterministic tie-breaking: min(y), then min(x)
        y_indices, x_indices = np.where(dist_map == max_dist)
        cy = int(y_indices[0])
        cx = int(x_indices[0])

        # Rasterize candidate Disk(cx, cy, r=3)
        disk_canvas = np.zeros_like(c_max_mask, dtype=np.uint8)
        cv2.circle(disk_canvas, (cx, cy), FG_FALLBACK_DISK_RADIUS_PX, color=1, thickness=-1)

        # STRICT PROTOCOL RULE: Disk is intersected with C_max, NOT global V_work
        s_disk = (disk_canvas == 1) & (c_max_mask == 1)
        s_disk_mask = s_disk.astype(np.uint8)
        s_disk_pixels = int(np.sum(s_disk_mask > 0))

        diag["final_seed_pixels"] = s_disk_pixels

        if s_disk_pixels < FG_FALLBACK_MIN_AREA_PX:
            diag["halt_code"] = HALT_TRIMAP_INSUFFICIENT_FG_SEEDS
            return None, diag

        return s_disk_mask, diag


# ==============================================================================
# 2. CONDITION C1: AUTONOMOUS CANDIDATE BACKGROUND SEED GENERATOR
# ==============================================================================
class C1AutonomousSeedGenerator:
    """
    Implements Condition C1 candidate background seed generation.
    Enforces border foliage screening, multi-cue consensus filtering,
    and minimum/maximum quota gates.
    """

    @staticmethod
    def generate_candidate_background_seeds(
        img_work: np.ndarray,
        otsu_veg_work: np.ndarray,
        s_fg_work: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Generates C1 candidate background seed mask in working resolution.
        Returns: (s_auto_bg, diagnostic_metadata)
        """
        h_work, w_work = img_work.shape[:2]
        canvas_pixels = w_work * h_work

        diag: Dict[str, Any] = {
            "condition": "C1_AUTONOMOUS_CANDIDATE",
            "border_frame_pixels": 0,
            "border_foliage_pixels": 0,
            "border_foliage_ratio": 0.0,
            "tier_classification": None,
            "candidate_bg_pixels": 0,
            "canvas_percentage": 0.0,
            "num_components": 0,
            "largest_component_area": 0,
            "halt_code": None,
            "purity_disclaimer": (
                "Candidate background seeds are unverified screening heuristics. "
                "No claim of ground-truth non-plant purity is made without anatomical validation."
            )
        }

        # 1. Border Margin Band Definition (outer 5%)
        dx = max(1, deterministic_round(C1_BORDER_FRAME_FRACTION * w_work))
        dy = max(1, deterministic_round(C1_BORDER_FRAME_FRACTION * h_work))

        border_band = np.ones((h_work, w_work), dtype=bool)
        border_band[dy:h_work - dy, dx:w_work - dx] = False

        border_px_count = int(np.sum(border_band))
        border_foliage_px = int(np.sum(border_band & (otsu_veg_work > 0)))
        r_frame = border_foliage_px / float(max(1, border_px_count))

        diag["border_frame_pixels"] = border_px_count
        diag["border_foliage_pixels"] = border_foliage_px
        diag["border_foliage_ratio"] = round(r_frame, 4)

        if r_frame <= 0.05:
            diag["tier_classification"] = "Tier 1 (<= 5%)"
        elif r_frame <= C1_TIER3_THRESHOLD:
            diag["tier_classification"] = "Tier 2 (> 5% and <= 15%)"
        else:
            diag["tier_classification"] = "Tier 3 (> 15%)"

        # Tier 3 Screening: Hard Halt
        if r_frame > C1_TIER3_THRESHOLD:
            diag["halt_code"] = HALT_TRIMAP_SAFE_BG_UNAVAILABLE
            return None, diag

        # 2. Multi-Cue Consensus Filtering inside border_band
        # (a) Colorimetric: ExG < -5.0 AND HSV Saturation < 0.85
        b = img_work[:, :, 0].astype(np.float64)
        g = img_work[:, :, 1].astype(np.float64)
        r = img_work[:, :, 2].astype(np.float64)
        exg = 2.0 * g - r - b

        hsv = cv2.cvtColor(img_work, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float64) / 255.0

        color_pass = (exg < C1_EXG_MAX_THRESHOLD) & (sat < C1_HSV_SATURATION_MAX) & border_band

        # (b) Geometric: Distance from foreground seeds >= round(0.08 * min(W, H))
        min_dim = min(w_work, h_work)
        d_min_req = deterministic_round(C1_MIN_DIST_FROM_FG_FRACTION * min_dim)

        inv_fg = (s_fg_work == 0).astype(np.uint8)
        dist_from_fg = cv2.distanceTransform(src=inv_fg, distanceType=cv2.DIST_L2, maskSize=5)
        geom_pass = dist_from_fg >= float(d_min_req)

        consensus_raw = color_pass & geom_pass

        # (c) Coherence: Belongs to a 4-connected component in border >= 100 px
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(
            consensus_raw.astype(np.uint8), connectivity=4
        )

        s_auto_bg = np.zeros((h_work, w_work), dtype=np.uint8)
        comp_count = 0
        largest_area = 0

        for lbl in range(1, num_cc):
            area_k = int(stats_cc[lbl, cv2.CC_STAT_AREA])
            if area_k >= C1_MIN_COMPONENT_AREA_PX:
                s_auto_bg[labels_cc == lbl] = 1
                comp_count += 1
                if area_k > largest_area:
                    largest_area = area_k

        total_seed_px = int(np.sum(s_auto_bg > 0))
        diag["candidate_bg_pixels"] = total_seed_px
        diag["canvas_percentage"] = round((total_seed_px / float(canvas_pixels)) * 100.0, 4)
        diag["num_components"] = comp_count
        diag["largest_component_area"] = largest_area

        # 3. Minimum & Maximum Quota Gates
        min_quota = max(C1_MIN_SEED_QUOTA_FLOOR_PX, deterministic_round(C1_MIN_SEED_QUOTA_FRACTION * canvas_pixels))
        max_quota = deterministic_round(C1_MAX_SEED_DOMINANCE_FRACTION * canvas_pixels)

        if total_seed_px < min_quota:
            diag["halt_code"] = HALT_TRIMAP_SAFE_BG_UNAVAILABLE
            return None, diag

        if total_seed_px > max_quota:
            diag["halt_code"] = HALT_TRIMAP_BG_SEED_DOMINANCE
            return None, diag

        # 4. Collision Gate: S_auto_bg ∩ S_fg must be empty
        collision = np.sum((s_auto_bg > 0) & (s_fg_work > 0))
        if collision > 0:
            diag["halt_code"] = HALT_TRIMAP_SEED_COLLISION
            return None, diag

        return s_auto_bg, diag


# ==============================================================================
# 3. CONDITION C2: HUMAN-ASSISTED SEED MANAGER (Addendum 003 Section 2)
# ==============================================================================
class C2HumanAssistedSeedManager:
    """
    Manages human-assisted background seeds under Condition C2.
    Enforces native-resolution coordinate authority, scanline rasterization,
    nearest-neighbor resampling, 5-point validation assertions, and the
    zero auto-modification mandate.
    """

    @staticmethod
    def rasterize_native_seeds(
        orig_w: int,
        orig_h: int,
        rectangles: Optional[List[List[int]]] = None,
        polygons: Optional[List[List[List[int]]]] = None
    ) -> np.ndarray:
        """
        Rasterizes authoritative native-resolution seed mask.
        - Rectangles: half-open intervals [x1, y1, x2, y2] -> mask[y1:y2, x1:x2] = 1.
        - Polygons: ordered integer vertices -> cv2.fillPoly with even-odd rule.
        """
        mask_native = np.zeros((orig_h, orig_w), dtype=np.uint8)

        if rectangles:
            for rect in rectangles:
                x1, y1, x2, y2 = rect
                # Enforce half-open bounds clipping to canvas
                x1_cl = max(0, min(orig_w, x1))
                x2_cl = max(0, min(orig_w, x2))
                y1_cl = max(0, min(orig_h, y1))
                y2_cl = max(0, min(orig_h, y2))
                mask_native[y1_cl:y2_cl, x1_cl:x2_cl] = 1

        if polygons:
            for poly in polygons:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(mask_native, [pts], color=1)

        return mask_native

    @staticmethod
    def validate_and_resample_c2_seeds(
        s_native: np.ndarray,
        s_fg_work: np.ndarray,
        b_core_native: Optional[np.ndarray],
        work_w: int,
        work_h: int
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Resamples native mask to working resolution and evaluates the 5-point
        validation suite strictly according to Addendum 003 Section 2.
        Zero Auto-Modification: Any violation halts immediately without resizing or redrawing.
        """
        diag: Dict[str, Any] = {
            "condition": "C2_HUMAN_ASSISTED_DIAGNOSTIC",
            "formal_tag": LABEL_HUMAN_ASSISTED,
            "native_seed_pixels": int(np.sum(s_native > 0)),
            "working_seed_pixels": 0,
            "canvas_percentage": 0.0,
            "num_components": 0,
            "halt_code": None,
        }

        # 1. Native Reference Overlap Validation against B_core
        if b_core_native is not None:
            overlap_native = int(np.sum((s_native > 0) & (b_core_native > 0)))
            if overlap_native > 0:
                diag["halt_code"] = HALT_EVALUATION_INVALID_SEED_CONTAMINATION
                diag["overlap_native_pixels"] = overlap_native
                return None, diag

        # 2. Resample to Working Resolution via cv2.INTER_NEAREST
        s_work = cv2.resize(
            s_native,
            (work_w, work_h),
            interpolation=INTERPOLATION_MASK_RESAMPLING
        )
        working_px = int(np.sum(s_work > 0))
        canvas_px = work_w * work_h
        frac = working_px / float(max(1, canvas_px))

        diag["working_seed_pixels"] = working_px
        diag["canvas_percentage"] = round(frac * 100.0, 4)

        # Assertion 1: Area Bounds [50, 500] px
        if working_px < C2_WORKING_SEED_MIN_PX or working_px > C2_WORKING_SEED_MAX_PX:
            diag["halt_code"] = HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS
            return None, diag

        # Assertion 2: Canvas Fraction <= 0.005 (0.5%)
        if frac > C2_WORKING_CANVAS_MAX_FRACTION:
            diag["halt_code"] = HALT_SEED_CANVAS_FRACTION_EXCEEDED
            return None, diag

        # Assertion 3: Connected Component Topology (1 or 2 components)
        num_labels, _, _, _ = cv2.connectedComponentsWithStats(s_work, connectivity=8)
        comp_count = num_labels - 1
        diag["num_components"] = comp_count
        if comp_count not in C2_ALLOWED_COMPONENTS:
            diag["halt_code"] = HALT_SEED_TOPOLOGY_VIOLATION
            return None, diag

        # Assertion 4: Working Foreground Seed Collision Check
        collision = int(np.sum((s_work > 0) & (s_fg_work > 0)))
        if collision > 0:
            diag["halt_code"] = HALT_TRIMAP_SEED_COLLISION
            diag["collision_pixels"] = collision
            return None, diag

        return s_work, diag
