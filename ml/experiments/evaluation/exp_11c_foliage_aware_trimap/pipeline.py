"""
Exp-11C: Main Foliage-Aware Trimap Pipeline Architecture
Governing Framework: Frozen Revision 005 + Addenda 001, 002, and 003.

Strict Scientific Safeguards:
- Condition C0: Uses only existing frozen baseline artifacts. Zero mutation of baseline files.
- Condition C1: Autonomous candidate generation with strict halt on Tier 3 border foliage (>15%).
- Condition C2: Human-assisted diagnostic path with native coordinate authority and 5-point validation.
- Zero auto-modification rule: Any invalid seed halts immediately; no resizing or redrawing.
- Hard Execution Boundary: Gate 3C and Gate 4C remain strictly LOCKED. Image processing on actual
  experiment samples is prohibited under Gate 2C-2 authorization.
"""

from typing import Dict, Any, Tuple, Optional, List
import os
import json
import numpy as np
import cv2

from .constants import (
    EXPERIMENT_ID,
    GOVERNING_PROTOCOL,
    RNG_SEED,
    COND_C0,
    COND_C1,
    COND_C2,
    LABEL_HUMAN_ASSISTED,
    LABEL_AUTONOMOUS,
    LABEL_FROZEN_BASELINE,
    GRABCUT_ITERATIONS,
    INTERPOLATION_MASK_RESAMPLING,
)
from .seed_manager import (
    compute_working_dimensions,
    ForegroundSeedGenerator,
    C1AutonomousSeedGenerator,
    C2HumanAssistedSeedManager,
)
from .trimap_builder import TrimapBuilder
from .post_processor import TopologyPostProcessor
from .metrics import (
    compute_topology_metrics,
    compute_evaluation_metrics,
)


class Exp11CPipeline:
    """
    Main pipeline controller for Exp-11C.
    Enforces condition boundaries, deterministic seeding, and strict gate authorization checks.
    """

    def __init__(self, allow_sample_execution: bool = False):
        """
        Initializes pipeline.
        allow_sample_execution MUST remain False under Gate 2C-2 authorization.
        """
        self.allow_sample_execution = allow_sample_execution

    # ==========================================================================
    # CONDITION C0: FROZEN BASELINE PATH (Revision 005 Section 1)
    # ==========================================================================
    @staticmethod
    def load_frozen_baseline_record(
        sample_id: str,
        baseline_metrics_path: str = "ml/experiments/evaluation/exp_11_dry_run_test/dry_run_summary.json"
    ) -> Dict[str, Any]:
        """
        Retrieves existing frozen baseline data without re-executing or mutating baseline artifacts.
        Strictly reads the verified on-disk dry_run_summary.json list structure.
        """
        if not os.path.exists(baseline_metrics_path):
            raise FileNotFoundError(f"Frozen baseline metrics artifact not found: {baseline_metrics_path}")

        try:
            with open(baseline_metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed JSON in baseline artifact '{baseline_metrics_path}': {exc.msg}",
                exc.doc,
                exc.pos
            )

        if not isinstance(data, list):
            raise ValueError(
                f"Unexpected schema in baseline artifact '{baseline_metrics_path}': expected JSON list, got {type(data).__name__}"
            )

        matched_record = None
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Unexpected schema in baseline artifact '{baseline_metrics_path}': list item is not a dictionary ({type(item).__name__})"
                )
            item_id = item.get("sample_id", "")
            if sample_id == item_id or sample_id in item_id or (item_id and item_id in sample_id):
                matched_record = item
                break

        if matched_record is None:
            raise KeyError(f"Sample '{sample_id}' not found in frozen baseline artifact: {baseline_metrics_path}")

        if "metrics_cleaned" not in matched_record and "metrics_baseline" not in matched_record:
            raise ValueError(
                f"Baseline record for sample '{sample_id}' in '{baseline_metrics_path}' does not contain metrics"
            )

        # Primary metrics from cleaned post-processing, with baseline as comparison
        primary_metrics = matched_record.get("metrics_cleaned") or matched_record.get("metrics_baseline")

        return {
            "condition": COND_C0,
            "formal_tag": LABEL_FROZEN_BASELINE,
            "sample_id": matched_record.get("sample_id", sample_id),
            "sample_name": matched_record.get("sample_name", ""),
            "provenance": baseline_metrics_path,
            "metrics": primary_metrics,
            "metrics_baseline": matched_record.get("metrics_baseline"),
            "metrics_cleaned": matched_record.get("metrics_cleaned"),
            "raw_record": matched_record,
            "status": "FROZEN_BASELINE_PRESERVED"
        }

    # ==========================================================================
    # CONDITION C1: AUTONOMOUS CANDIDATE PREPARATION & TRIMAP
    # ==========================================================================
    @staticmethod
    def prepare_c1_autonomous_trimap(
        img_work: np.ndarray,
        otsu_veg_work: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Prepares C1 autonomous candidate trimap.
        Applies border foliage screening and multi-cue consensus filtering.
        Haults immediately if Tier 3 border foliage (>15%) is detected.
        """
        h_work, w_work = img_work.shape[:2]

        # 1. Generate Foreground Seeds
        s_fg, fg_diag = ForegroundSeedGenerator.generate_foreground_seeds(
            otsu_veg_work, w_work, h_work
        )
        if s_fg is None:
            return None, {
                "condition": COND_C1,
                "status": "HALTED",
                "halt_code": fg_diag["halt_code"],
                "foreground_diagnostics": fg_diag
            }

        # 2. Generate Candidate Background Seeds
        s_auto_bg, bg_diag = C1AutonomousSeedGenerator.generate_candidate_background_seeds(
            img_work, otsu_veg_work, s_fg
        )
        if s_auto_bg is None:
            return None, {
                "condition": COND_C1,
                "status": "HALTED",
                "halt_code": bg_diag["halt_code"],
                "background_diagnostics": bg_diag,
                "foreground_diagnostics": fg_diag
            }

        # 3. Assemble Multi-Zone Trimap
        trimap, trimap_stats = TrimapBuilder.build_foliage_aware_trimap(
            w_work, h_work, s_fg, s_auto_bg, COND_C1
        )

        metadata: Dict[str, Any] = {
            "condition": COND_C1,
            "formal_tag": LABEL_AUTONOMOUS,
            "status": "READY_FOR_SEGMENTATION",
            "foreground_diagnostics": fg_diag,
            "background_diagnostics": bg_diag,
            "trimap_statistics": trimap_stats
        }

        return trimap, metadata

    # ==========================================================================
    # CONDITION C2: HUMAN-ASSISTED DIAGNOSTIC PREPARATION & TRIMAP
    # ==========================================================================
    @staticmethod
    def prepare_c2_human_assisted_trimap(
        img_work: np.ndarray,
        otsu_veg_work: np.ndarray,
        orig_w: int,
        orig_h: int,
        work_w: int,
        work_h: int,
        rectangles: Optional[List[List[int]]] = None,
        polygons: Optional[List[List[List[int]]]] = None,
        b_core_native: Optional[np.ndarray] = None
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Prepares C2 human-assisted diagnostic trimap.
        Rasterizes authoritative native seeds, applies nearest-neighbor resize,
        and enforces the 5-point validation assertion suite.
        """
        # 1. Generate Foreground Seeds
        s_fg, fg_diag = ForegroundSeedGenerator.generate_foreground_seeds(
            otsu_veg_work, work_w, work_h
        )
        if s_fg is None:
            return None, {
                "condition": COND_C2,
                "formal_tag": LABEL_HUMAN_ASSISTED,
                "status": "HALTED",
                "halt_code": fg_diag["halt_code"],
                "foreground_diagnostics": fg_diag
            }

        # 2. Rasterize Authoritative Native Seeds
        s_native = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=rectangles, polygons=polygons
        )

        # 3. Resample & Validate 5-Point Assertions
        s_work, c2_diag = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native=s_native,
            s_fg_work=s_fg,
            b_core_native=b_core_native,
            work_w=work_w,
            work_h=work_h
        )

        if s_work is None:
            return None, {
                "condition": COND_C2,
                "formal_tag": LABEL_HUMAN_ASSISTED,
                "status": "HALTED",
                "halt_code": c2_diag["halt_code"],
                "c2_diagnostics": c2_diag,
                "foreground_diagnostics": fg_diag
            }

        # 4. Assemble Multi-Zone Trimap
        trimap, trimap_stats = TrimapBuilder.build_foliage_aware_trimap(
            work_w, work_h, s_fg, s_work, COND_C2
        )

        metadata: Dict[str, Any] = {
            "condition": COND_C2,
            "formal_tag": LABEL_HUMAN_ASSISTED,
            "status": "READY_FOR_SEGMENTATION",
            "foreground_diagnostics": fg_diag,
            "c2_diagnostics": c2_diag,
            "trimap_statistics": trimap_stats
        }

        return trimap, metadata

    # ==========================================================================
    # CORE SEGMENTATION EXECUTION & POST-PROCESSING
    # ==========================================================================
    def execute_grabcut_and_postprocessing(
        self,
        img_work: np.ndarray,
        trimap_work: np.ndarray,
        orig_w: int,
        orig_h: int
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Executes GrabCut and (8, 4) digital topology cleanup.
        Strict Safeguard: Raises PermissionError if allow_sample_execution is False.
        """
        if not self.allow_sample_execution:
            raise PermissionError(
                "Gate 3C is LOCKED. Execution on actual sample cohort is strictly prohibited in Gate 2C-2."
            )

        # Deterministic single-threaded execution and RNG initialization (Protocol Section 4.1 & Addenda)
        cv2.setNumThreads(1)
        cv2.setRNGSeed(RNG_SEED)
        np.random.seed(RNG_SEED)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        mask = trimap_work.copy()
        cv2.grabCut(
            img_work,
            mask,
            None,
            bgd_model,
            fgd_model,
            GRABCUT_ITERATIONS,
            cv2.GC_INIT_WITH_MASK
        )

        # Extract Raw Cut Mask: Foreground is GC_FGD or GC_PR_FGD
        raw_cut = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

        # Post-Processing Step 1: Bounded Hole Infilling (Addendum 003)
        infilled_mask, hole_diag = TopologyPostProcessor.apply_bounded_hole_infilling(raw_cut)

        # Post-Processing Step 2: Small-Noise Removal (Substantial secondary components preserved)
        cleaned_work, noise_diag = TopologyPostProcessor.cleanup_small_noise(infilled_mask)

        # Native-Resolution Mask Derivation via cv2.INTER_NEAREST
        cleaned_native = cv2.resize(
            cleaned_work,
            (orig_w, orig_h),
            interpolation=INTERPOLATION_MASK_RESAMPLING
        )

        topo_metrics = compute_topology_metrics(cleaned_native, orig_h, orig_w)
        struct_pass, struct_msg, struct_flags = TopologyPostProcessor.screen_mask_structure(
            topo_metrics, orig_h, orig_w
        )

        postprocess_report = {
            "hole_infilling_diagnostics": hole_diag,
            "noise_cleanup_diagnostics": noise_diag,
            "topology_metrics_native": topo_metrics,
            "structural_screening": {
                "passed": struct_pass,
                "message": struct_msg,
                "flags": struct_flags
            }
        }

        return raw_cut, cleaned_native, postprocess_report
