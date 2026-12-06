"""
Exp-11C: Comprehensive Static Verification & Non-Image Unit Test Suite
Governing Framework: Frozen Revision 005 + Addenda 001, 002, and 003.

Strict Scientific Safeguards:
- Static verification only.
- Uses purely synthetic in-memory dummy numpy arrays (100x100 to 512x512).
- Zero sample image loading. Zero dataset modifications. Zero checkpoint loading.
- Validates all frozen constants, halt conditions, structural assertions, and digital topology rules.
"""

import unittest
import os
import json
import tempfile
import numpy as np
import cv2

from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.constants import (
    EXPERIMENT_ID,
    RNG_SEED,
    COND_C0,
    COND_C1,
    COND_C2,
    LABEL_HUMAN_ASSISTED,
    LABEL_AUTONOMOUS,
    LABEL_FROZEN_BASELINE,
    STATE_GC_BGD,
    STATE_GC_FGD,
    STATE_GC_PR_BGD,
    STATE_GC_PR_FGD,
    C1_TIER3_THRESHOLD,
    C1_EXG_MAX_THRESHOLD,
    C1_HSV_SATURATION_MAX,
    C1_MIN_COMPONENT_AREA_PX,
    C1_MAX_SEED_DOMINANCE_FRACTION,
    C2_WORKING_SEED_MIN_PX,
    C2_WORKING_SEED_MAX_PX,
    C2_WORKING_CANVAS_MAX_FRACTION,
    C2_ALLOWED_COMPONENTS,
    HOLE_MAX_LCC_AREA_RATIO,
    NOISE_REMOVAL_MIN_AREA_PX,
    FEASIBILITY_COVERAGE_MIN,
    FEASIBILITY_COVERAGE_MAX,
    HALT_TRIMAP_SAFE_BG_UNAVAILABLE,
    HALT_TRIMAP_BG_SEED_DOMINANCE,
    HALT_TRIMAP_INSUFFICIENT_FG_SEEDS,
    HALT_TRIMAP_SEED_COLLISION,
    HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS,
    HALT_SEED_CANVAS_FRACTION_EXCEEDED,
    HALT_SEED_TOPOLOGY_VIOLATION,
    HALT_EVALUATION_INVALID_SEED_CONTAMINATION,
    HALT_STRUCTURAL_FAILURE_EMPTY_LCC,
)
from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.seed_manager import (
    deterministic_round,
    compute_working_dimensions,
    ForegroundSeedGenerator,
    C1AutonomousSeedGenerator,
    C2HumanAssistedSeedManager,
)
from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.trimap_builder import TrimapBuilder
from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.post_processor import TopologyPostProcessor
from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.metrics import (
    compute_topology_metrics,
    compute_perimeter_attachment_ratio,
    compute_evaluation_metrics,
)
from ml.experiments.evaluation.exp_11c_foliage_aware_trimap.pipeline import Exp11CPipeline


class TestExp11CStaticVerification(unittest.TestCase):
    """
    Test suite verifying the Exp-11C pipeline implementation strictly through static
    and synthetic unit checks.
    """

    # ==========================================================================
    # 1. CONSTANTS & ROUNDING VERIFICATION
    # ==========================================================================
    def test_constants_and_rounding(self):
        """Verifies deterministic rounding and frozen constants."""
        self.assertEqual(EXPERIMENT_ID, "Exp-11C")
        self.assertEqual(RNG_SEED, 42)
        self.assertEqual(C1_TIER3_THRESHOLD, 0.15)
        self.assertEqual(C1_EXG_MAX_THRESHOLD, -5.0)
        self.assertEqual(C1_HSV_SATURATION_MAX, 0.85)
        self.assertEqual(C1_MIN_COMPONENT_AREA_PX, 100)
        self.assertEqual(C1_MAX_SEED_DOMINANCE_FRACTION, 0.20)
        self.assertEqual(C2_WORKING_SEED_MIN_PX, 50)
        self.assertEqual(C2_WORKING_SEED_MAX_PX, 500)
        self.assertEqual(C2_WORKING_CANVAS_MAX_FRACTION, 0.005)
        self.assertEqual(HOLE_MAX_LCC_AREA_RATIO, 0.10)
        self.assertEqual(NOISE_REMOVAL_MIN_AREA_PX, 100)

        # Python ties-to-even test
        self.assertEqual(deterministic_round(2.5), 2)
        self.assertEqual(deterministic_round(3.5), 4)
        self.assertEqual(deterministic_round(4.5), 4)
        self.assertEqual(deterministic_round(5.5), 6)

    def test_working_dimensions_scaling(self):
        """Verifies working dimensions scaling on the 3 pilot image geometries."""
        # Sample 1: 5312 x 2988 -> 288 x 512
        w1, h1, s1 = compute_working_dimensions(2988, 5312)
        self.assertEqual((w1, h1), (288, 512))

        # Sample 2: 287 x 432 -> 512 x 340
        w2, h2, s2 = compute_working_dimensions(432, 287)
        self.assertEqual((w2, h2), (512, 340))

        # Sample 3: 499 x 750 -> 512 x 341
        w3, h3, s3 = compute_working_dimensions(750, 499)
        self.assertEqual((w3, h3), (512, 341))

    # ==========================================================================
    # 2. FOREGROUND SEED GENERATOR & FALLBACK RESTRICTION
    # ==========================================================================
    def test_foreground_seed_primary_erosion(self):
        """Verifies primary morphological erosion on large central component."""
        work_w, work_h = 200, 200
        veg = np.zeros((work_h, work_w), dtype=np.uint8)
        # Create a large central block of vegetation (80x80 = 6400 px) in center [60:140, 60:140]
        veg[60:140, 60:140] = 1

        s_fg, diag = ForegroundSeedGenerator.generate_foreground_seeds(veg, work_w, work_h)
        self.assertIsNotNone(s_fg)
        self.assertEqual(diag["strategy"], "PRIMARY_MORPHOLOGICAL_EROSION")
        self.assertFalse(diag["fallback_applied"])
        self.assertGreaterEqual(diag["final_seed_pixels"], 50)
        # Verify seeds are strictly within the central component
        self.assertTrue(np.all((s_fg == 1) <= (veg == 1)))

    def test_foreground_seed_component_restricted_fallback(self):
        """
        Verifies that when primary erosion is insufficient, fallback selects
        Disk(cx, cy, r=3) ∩ C_max strictly restricted to C_max.
        """
        work_w, work_h = 200, 200
        veg = np.zeros((work_h, work_w), dtype=np.uint8)
        # Create a thin diagonal/narrow central structure (e.g. 5x40 = 200 px) where erosion leaves < 50 px
        veg[95:105, 80:120] = 1  # 10x40 = 400 px, erosion with k=5 leaves 6x36 = 216 px
        # Make a smaller one: 8x12 = 96 px. Erosion with k=5 leaves 4x8 = 32 px (< 50)
        veg.fill(0)
        veg[96:104, 94:106] = 1  # 8x12 = 96 px

        s_fg, diag = ForegroundSeedGenerator.generate_foreground_seeds(veg, work_w, work_h)
        self.assertIsNotNone(s_fg)
        self.assertTrue(diag["fallback_applied"])
        self.assertEqual(diag["strategy"], "COMPONENT_RESTRICTED_DISK_FALLBACK")
        # Ensure fallback disk is strictly inside C_max (never outside)
        self.assertTrue(np.all((s_fg == 1) <= (veg == 1)))
        self.assertGreaterEqual(diag["final_seed_pixels"], 20)

    # ==========================================================================
    # 3. CONDITION C1 AUTONOMOUS BACKGROUND SEED TESTS
    # ==========================================================================
    def test_c1_tier3_border_foliage_halt(self):
        """Verifies that Tier 3 border foliage (>15%) immediately halts C1."""
        work_w, work_h = 200, 200
        img = np.full((work_h, work_w, 3), 100, dtype=np.uint8)
        veg = np.zeros((work_h, work_w), dtype=np.uint8)
        # Fill border frame with foliage (>15%)
        # Border frame is outer 5%: dx=10, dy=10. Total border px = 200*200 - 180*180 = 7600 px.
        # Set 2000 pixels in the border to foliage -> 2000 / 7600 = 26.3% (>15% Tier 3)
        veg[:10, :] = 1  # 10 * 200 = 2000 pixels
        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[90:110, 90:110] = 1

        s_auto_bg, diag = C1AutonomousSeedGenerator.generate_candidate_background_seeds(img, veg, s_fg)
        self.assertIsNone(s_auto_bg)
        self.assertEqual(diag["halt_code"], HALT_TRIMAP_SAFE_BG_UNAVAILABLE)
        self.assertEqual(diag["tier_classification"], "Tier 3 (> 15%)")

    def test_c1_candidate_seed_success(self):
        """Verifies candidate background seed generation when border is clear."""
        work_w, work_h = 200, 200
        # Create an image where the border has non-plant substrate: ExG < -5, sat < 0.85
        # Blue/gray surface: B=120, G=80, R=80 -> ExG = 2*80 - 80 - 120 = -40 (< -5)
        img = np.zeros((work_h, work_w, 3), dtype=np.uint8)
        img[:, :] = [120, 80, 80]  # BGR

        veg = np.zeros((work_h, work_w), dtype=np.uint8)
        # Border foliage is 0% (Tier 1)
        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[90:110, 90:110] = 1  # Centered foreground seed

        s_auto_bg, diag = C1AutonomousSeedGenerator.generate_candidate_background_seeds(img, veg, s_fg)
        self.assertIsNotNone(s_auto_bg)
        self.assertEqual(diag["tier_classification"], "Tier 1 (<= 5%)")
        self.assertGreaterEqual(diag["candidate_bg_pixels"], 50)
        self.assertLessEqual(diag["canvas_percentage"], 20.0)
        # Collision check
        self.assertEqual(int(np.sum((s_auto_bg > 0) & (s_fg > 0))), 0)

    # ==========================================================================
    # 4. CONDITION C2 HUMAN-ASSISTED SEED 5-POINT VALIDATION TESTS
    # ==========================================================================
    def test_c2_5point_validation_suite(self):
        """Verifies all 5 assertions of Addendum 003 Section 2."""
        work_w, work_h = 200, 200
        orig_w, orig_h = 400, 400
        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[90:110, 90:110] = 1

        b_core_native = np.zeros((orig_h, orig_w), dtype=np.uint8)
        b_core_native[10:30, 10:30] = 1

        # Test Case A: Valid single rectangle seed
        # Native rect [40, 40, 80, 60] -> 40x20 = 800 native px.
        # Under scale=0.5 -> ~20x10 = 200 working px. Satisfies [50, 500] px and <= 0.5% (200 px of 40,000 = 0.5%).
        # Let's use 20x15 = 300 native px -> 10x7 = 70 working px.
        s_native_valid = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[[40, 40, 60, 55]]  # 20x15 = 300 px
        )
        s_work, diag = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_valid, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNotNone(s_work)
        self.assertIsNone(diag["halt_code"])
        self.assertEqual(diag["formal_tag"], LABEL_HUMAN_ASSISTED)
        self.assertIn(diag["num_components"], C2_ALLOWED_COMPONENTS)

        # Test Case B: Violation 1 - Area too small (< 50 px)
        s_native_tiny = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[[40, 40, 44, 44]]  # 4x4 = 16 native px -> 2x2 = 4 working px
        )
        s_work_fail, diag_fail = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_tiny, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_fail)
        self.assertEqual(diag_fail["halt_code"], HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS)

        # Test Case C: Violation 2 - Area too large (> 500 px)
        s_native_huge = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[[40, 40, 120, 120]]  # 80x80 = 6400 native px -> 40x40 = 1600 working px
        )
        s_work_huge, diag_huge = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_huge, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_huge)
        self.assertIn(diag_huge["halt_code"], [HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS, HALT_SEED_CANVAS_FRACTION_EXCEEDED])

        # Test Case D: Violation 3 - Topology violation (3 disjoint components)
        s_native_3comp = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[
                [40, 40, 56, 56],   # comp 1
                [100, 40, 116, 56], # comp 2
                [160, 40, 176, 56]  # comp 3
            ]
        )
        s_work_3comp, diag_3comp = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_3comp, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_3comp)
        self.assertEqual(diag_3comp["halt_code"], HALT_SEED_TOPOLOGY_VIOLATION)

        # Test Case E: Violation 4 - Collision with foreground seed
        s_native_collision = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[[180, 180, 204, 204]]  # maps to center [90:102, 90:102], overlapping s_fg
        )
        s_work_coll, diag_coll = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_collision, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_coll)
        self.assertEqual(diag_coll["halt_code"], HALT_TRIMAP_SEED_COLLISION)

        # Test Case F: Violation 5 - Overlap with evaluation reference B_core
        s_native_contam = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, rectangles=[[15, 15, 25, 25]]  # inside b_core_native [10:30, 10:30]
        )
        s_work_contam, diag_contam = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_contam, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_contam)
        self.assertEqual(diag_contam["halt_code"], HALT_EVALUATION_INVALID_SEED_CONTAMINATION)

    # ==========================================================================
    # 5. TRIMAP STATE ASSIGNMENT & ACCOUNTING
    # ==========================================================================
    def test_trimap_state_assignment(self):
        """Verifies complete GrabCut state allocation with GC_PR_BGD == 0."""
        work_w, work_h = 100, 100
        canvas_px = work_w * work_h

        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[40:60, 40:60] = 1  # 400 px
        s_bg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_bg[5:15, 5:15] = 1    # 100 px

        trimap, stats = TrimapBuilder.build_foliage_aware_trimap(
            work_w, work_h, s_fg, s_bg, COND_C1
        )

        self.assertEqual(stats["canvas_pixels"], canvas_px)
        self.assertEqual(stats["gc_fgd_pixels"], 400)
        self.assertEqual(stats["gc_bgd_pixels"], 100)
        self.assertEqual(stats["gc_pr_bgd_pixels"], 0)
        self.assertEqual(stats["gc_pr_fgd_pixels"], canvas_px - 500)
        self.assertEqual(stats["unlabeled_pixels"], 0)

        # Confirm all pixel values in trimap are valid
        unique_vals = set(np.unique(trimap))
        self.assertTrue(unique_vals.issubset({STATE_GC_BGD, STATE_GC_FGD, STATE_GC_PR_FGD}))
        self.assertNotIn(STATE_GC_PR_BGD, unique_vals)

    # ==========================================================================
    # 6. DIGITAL TOPOLOGY HOLE INFILLING (Addendum 003 Section 1 & Section 4)
    # ==========================================================================
    def test_bounded_hole_infilling_and_diagnostics(self):
        """Verifies hole infilling criteria, sorted lists, and empty LCC handling."""
        work_w, work_h = 100, 100
        raw_mask = np.zeros((work_h, work_w), dtype=np.uint8)

        # Create foreground LCC: 60x60 = 3600 px in [20:80, 20:80]
        raw_mask[20:80, 20:80] = 1

        # Hole 1: Interior qualifying hole (area = 100 px <= 0.10 * 3600 = 360)
        raw_mask[30:40, 30:40] = 0  # 10x10 = 100 px

        # Hole 2: Interior non-qualifying hole (area = 400 px > 360)
        raw_mask[45:65, 45:65] = 0  # 20x20 = 400 px

        infilled, diag = TopologyPostProcessor.apply_bounded_hole_infilling(raw_mask)

        self.assertEqual(diag["num_holes_detected"], 2)
        self.assertEqual(diag["num_holes_qualifying"], 1)
        self.assertEqual(diag["num_holes_infilled"], 1)
        # Check sorted descending lists
        self.assertEqual(diag["detected_hole_areas_list"], [400, 100])
        self.assertEqual(diag["qualifying_hole_areas_list"], [100])
        self.assertEqual(diag["infilled_pixels_sum"], 100)
        self.assertAlmostEqual(diag["infilled_to_lcc_ratio"], round(100.0 / diag["lcc_area"], 4))

        # Check that Hole 1 was infilled (became 1)
        self.assertTrue(np.all(infilled[30:40, 30:40] == 1))
        # Check that Hole 2 was NOT infilled (remains 0)
        self.assertTrue(np.all(infilled[45:65, 45:65] == 0))

    def test_empty_lcc_infill_protection(self):
        """Verifies Addendum 003 Section 4: empty LCC protection (null ratio, no division by zero)."""
        work_w, work_h = 100, 100
        empty_mask = np.zeros((work_h, work_w), dtype=np.uint8)

        infilled, diag = TopologyPostProcessor.apply_bounded_hole_infilling(empty_mask)
        self.assertTrue(diag["empty_lcc_flag"])
        self.assertIsNone(diag["infilled_to_lcc_ratio"])  # null
        self.assertEqual(diag["num_holes_qualifying"], 0)
        self.assertEqual(diag["infilled_pixels_sum"], 0)

        # Screen structure must flag structural failure
        metrics = {"fg_area": 0, "coverage_pct": 0.0}
        passed, msg, flags = TopologyPostProcessor.screen_mask_structure(metrics, work_h, work_w)
        self.assertFalse(passed)
        self.assertEqual(msg, HALT_STRUCTURAL_FAILURE_EMPTY_LCC)

    # ==========================================================================
    # 7. PERIMETER ATTACHMENT RATIO (PAR)
    # ==========================================================================
    def test_par_formula(self):
        """Verifies PAR calculation on native resolution binary masks."""
        # Case A: Centered mask not touching border -> PAR == 0.0
        mask_centered = np.zeros((100, 100), dtype=np.uint8)
        mask_centered[30:70, 30:70] = 1
        par_centered = compute_perimeter_attachment_ratio(mask_centered)
        self.assertEqual(par_centered, 0.0)

        # Case B: Mask touching canvas border -> PAR > 0.0
        mask_border = np.zeros((100, 100), dtype=np.uint8)
        mask_border[0:40, 0:40] = 1  # Touches top and left border
        par_border = compute_perimeter_attachment_ratio(mask_border)
        self.assertGreater(par_border, 0.0)

    # ==========================================================================
    # 8. HARD PERMISSION GUARDRAIL
    # ==========================================================================
    def test_execution_guardrail(self):
        """Verifies that actual image execution is blocked under Gate 2C-2."""
        pipeline = Exp11CPipeline(allow_sample_execution=False)
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        dummy_trimap = np.zeros((100, 100), dtype=np.uint8)

        with self.assertRaises(PermissionError):
            pipeline.execute_grabcut_and_postprocessing(dummy_img, dummy_trimap, 100, 100)

    # ==========================================================================
    # 9. CONDITION C0 FROZEN BASELINE LOADER TESTS (F-001)
    # ==========================================================================
    def test_c0_baseline_loader_success(self):
        """Verifies C0 loader successfully parses actual dry_run_summary.json without mutation."""
        for sample_id in ["sample_01", "sample_02", "sample_03"]:
            rec = Exp11CPipeline.load_frozen_baseline_record(sample_id)
            self.assertEqual(rec["condition"], COND_C0)
            self.assertEqual(rec["formal_tag"], LABEL_FROZEN_BASELINE)
            self.assertIn(sample_id, rec["sample_id"])
            self.assertIn("metrics", rec)
            self.assertIn("fg_area", rec["metrics"])
            self.assertGreater(rec["metrics"]["fg_area"], 0)
            self.assertEqual(rec["status"], "FROZEN_BASELINE_PRESERVED")

    def test_c0_baseline_loader_missing_sample(self):
        """Verifies KeyError when querying a nonexistent sample ID."""
        with self.assertRaises(KeyError):
            Exp11CPipeline.load_frozen_baseline_record("sample_99_nonexistent")

    def test_c0_baseline_loader_missing_file(self):
        """Verifies FileNotFoundError when baseline metrics file path does not exist."""
        with self.assertRaises(FileNotFoundError):
            Exp11CPipeline.load_frozen_baseline_record(
                "sample_01",
                baseline_metrics_path="ml/experiments/evaluation/nonexistent_dir/summary.json"
            )

    def test_c0_baseline_loader_invalid_schema(self):
        """Verifies ValueError when JSON is not a list or contains non-dict items."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write(json.dumps({"error": "not a list"}))
            temp_path = f.name
        try:
            with self.assertRaises(ValueError):
                Exp11CPipeline.load_frozen_baseline_record("sample_01", baseline_metrics_path=temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        # Also test list of non-dict items
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write(json.dumps(["string_item", 123]))
            temp_path2 = f.name
        try:
            with self.assertRaises(ValueError):
                Exp11CPipeline.load_frozen_baseline_record("sample_01", baseline_metrics_path=temp_path2)
        finally:
            if os.path.exists(temp_path2):
                os.remove(temp_path2)

    def test_c0_baseline_loader_malformed_json(self):
        """Verifies JSONDecodeError when baseline metrics file has malformed JSON."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{malformed json content: [unclosed")
            temp_path = f.name
        try:
            with self.assertRaises(json.JSONDecodeError):
                Exp11CPipeline.load_frozen_baseline_record("sample_01", baseline_metrics_path=temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    # ==========================================================================
    # 10. CONDITION C2 SYNTHETIC POLYGON RASTERIZATION & VALIDATION TESTS (F-004)
    # ==========================================================================
    def test_c2_polygon_native_rasterization_and_determinism(self):
        """
        Verifies native-coordinate polygon rasterization with integer vertices
        and deterministic output across repeated calls.
        """
        orig_w, orig_h = 400, 400
        # Synthetic polygon with integer vertices: convex quadrilateral in native coords
        poly = [[40, 40], [80, 40], [80, 70], [40, 70]]

        mask1 = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly]
        )
        mask2 = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly]
        )

        # Bitwise determinism
        self.assertTrue(np.array_equal(mask1, mask2))
        self.assertEqual(mask1.dtype, np.uint8)
        self.assertEqual(mask1.shape, (orig_h, orig_w))
        # Mask only contains binary values 0 and 1
        self.assertTrue(set(np.unique(mask1)).issubset({0, 1}))
        # Polygon should have positive rasterized area
        area = int(np.sum(mask1 > 0))
        self.assertGreater(area, 0)
        # Inside should be 1, outside should be 0
        self.assertEqual(mask1[50, 50], 1)
        self.assertEqual(mask1[10, 10], 0)

    def test_c2_polygon_nearest_neighbor_mapping(self):
        """
        Verifies that native polygon mask scales to working resolution via
        cv2.INTER_NEAREST without intermediate blurred or fractional values.
        """
        orig_w, orig_h = 400, 400
        work_w, work_h = 200, 200
        poly = [[40, 40], [70, 40], [70, 60], [40, 60]]  # 30x20 on 400x400

        mask_native = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly]
        )
        mask_work = cv2.resize(
            mask_native,
            (work_w, work_h),
            interpolation=cv2.INTER_NEAREST
        )

        # Check binary purity
        self.assertTrue(set(np.unique(mask_work)).issubset({0, 1}))
        self.assertEqual(mask_work.shape, (work_h, work_w))

    def test_c2_polygon_validation_success(self):
        """
        Verifies that a valid polygon conforming to all 5 assertions passes
        validate_and_resample_c2_seeds.
        """
        orig_w, orig_h = 400, 400
        work_w, work_h = 200, 200
        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[90:110, 90:110] = 1  # Centered foreground
        b_core_native = np.zeros((orig_h, orig_w), dtype=np.uint8)
        b_core_native[10:30, 10:30] = 1

        # Quadrilateral polygon in top-left region far from s_fg and b_core
        # Native: 20x15 px -> ~88 working px (within [50, 500], <= 0.5% canvas = 200 px of 40000)
        poly = [[40, 40], [60, 40], [60, 55], [40, 55]]
        s_native = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly]
        )

        s_work, diag = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNotNone(s_work)
        self.assertIsNone(diag["halt_code"])
        self.assertGreaterEqual(diag["working_seed_pixels"], 50)
        self.assertLessEqual(diag["working_seed_pixels"], 500)
        self.assertLessEqual(diag["canvas_percentage"], 0.5)
        self.assertIn(diag["num_components"], [1, 2])

    def test_c2_polygon_rejections(self):
        """
        Verifies rejections for polygon seeds:
        - Out-of-bounds (yielding < 50 working px)
        - Topology violation (3 disjoint polygons)
        - Area out-of-bounds (too small / too large)
        - Collision with foreground seed
        - Overlap with B_core reference
        """
        orig_w, orig_h = 400, 400
        work_w, work_h = 200, 200
        s_fg = np.zeros((work_h, work_w), dtype=np.uint8)
        s_fg[90:110, 90:110] = 1
        b_core_native = np.zeros((orig_h, orig_w), dtype=np.uint8)
        b_core_native[10:30, 10:30] = 1

        # Subcase 1: Out-of-bounds polygon (entirely outside canvas)
        poly_oob = [[500, 500], [550, 500], [550, 550], [500, 550]]
        s_native_oob = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_oob]
        )
        s_work_oob, diag_oob = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_oob, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_oob)
        self.assertEqual(diag_oob["halt_code"], HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS)

        # Subcase 2: Too small (< 50 working px)
        poly_small = [[40, 40], [44, 40], [44, 44], [40, 44]]  # 4x4 native -> 2x2 working = 4 px
        s_native_small = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_small]
        )
        s_work_small, diag_small = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_small, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_small)
        self.assertEqual(diag_small["halt_code"], HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS)

        # Subcase 3: Too large (> 500 working px)
        poly_large = [[40, 40], [140, 40], [140, 140], [40, 140]]  # 100x100 native -> 50x50 working = 2500 px
        s_native_large = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_large]
        )
        s_work_large, diag_large = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_large, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_large)
        self.assertIn(diag_large["halt_code"], [HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS, HALT_SEED_CANVAS_FRACTION_EXCEEDED])

        # Subcase 4: Topology violation (3 disjoint polygons, each well below canvas fraction)
        poly_1 = [[40, 40], [50, 40], [50, 50], [40, 50]]
        poly_2 = [[100, 40], [110, 40], [110, 50], [100, 50]]
        poly_3 = [[160, 40], [170, 40], [170, 50], [160, 50]]
        s_native_3p = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_1, poly_2, poly_3]
        )
        s_work_3p, diag_3p = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_3p, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_3p)
        self.assertEqual(diag_3p["halt_code"], HALT_SEED_TOPOLOGY_VIOLATION)

        # Subcase 5: Collision with foreground seed
        poly_fg_coll = [[180, 180], [204, 180], [204, 204], [180, 204]]  # maps to center overlapping s_fg
        s_native_coll = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_fg_coll]
        )
        s_work_coll, diag_coll = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_coll, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_coll)
        self.assertEqual(diag_coll["halt_code"], HALT_TRIMAP_SEED_COLLISION)

        # Subcase 6: Overlap with evaluation reference B_core
        poly_bcore = [[15, 15], [25, 15], [25, 25], [15, 25]]  # inside b_core_native [10:30, 10:30]
        s_native_bcore = C2HumanAssistedSeedManager.rasterize_native_seeds(
            orig_w, orig_h, polygons=[poly_bcore]
        )
        s_work_bcore, diag_bcore = C2HumanAssistedSeedManager.validate_and_resample_c2_seeds(
            s_native_bcore, s_fg, b_core_native, work_w, work_h
        )
        self.assertIsNone(s_work_bcore)
        self.assertEqual(diag_bcore["halt_code"], HALT_EVALUATION_INVALID_SEED_CONTAMINATION)

    # ==========================================================================
    # 11. DETERMINISM & THREADING (F-003)
    # ==========================================================================
    def test_cv2_single_threaded_setting(self):
        """Verifies cv2.setNumThreads(1) configuration call succeeds without error."""
        cv2.setNumThreads(1)
        self.assertEqual(cv2.getNumThreads(), 1)


if __name__ == "__main__":
    unittest.main()
