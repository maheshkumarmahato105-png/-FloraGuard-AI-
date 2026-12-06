"""
Exp-11C: Trimap Construction & State Assignment Module
Governing Framework: Frozen Revision 005 Section 2 & Addendum 003.

Strict Scientific Safeguards:
- Complete Trimap State Assignment: Every pixel in working resolution is assigned exactly one GrabCut state.
- In Condition C1 and Condition C2:
  - Base canvas is cv2.GC_PR_FGD (3).
  - Background seeds are cv2.GC_BGD (0).
  - Foreground seeds are cv2.GC_FGD (1).
  - Probable background cv2.GC_PR_BGD (2) is STRICTLY 0 pixels.
- Precedence hierarchy: Base -> Definite Background -> Definite Foreground.
- Collision gate enforces S_fg ∩ S_bg == 0 before trimap generation.
"""

from typing import Tuple, Dict, Any
import numpy as np

from .constants import (
    STATE_GC_BGD,
    STATE_GC_FGD,
    STATE_GC_PR_BGD,
    STATE_GC_PR_FGD,
    HALT_TRIMAP_SEED_COLLISION,
)


class TrimapBuilder:
    """
    Constructs deterministic GrabCut trimap arrays according to the frozen protocol.
    """

    @staticmethod
    def build_foliage_aware_trimap(
        work_w: int,
        work_h: int,
        s_fg_work: np.ndarray,
        s_bg_work: np.ndarray,
        condition_name: str
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Constructs the multi-zone trimap for C1 (Autonomous) or C2 (Human-Assisted).
        Enforces complete pixel labeling and zero-implicit-default assignment.
        """
        canvas_pixels = work_w * work_h

        # Collision Check (Redundant safety check)
        collision_count = int(np.sum((s_fg_work > 0) & (s_bg_work > 0)))
        if collision_count > 0:
            raise ValueError(f"Trimap seed collision detected: {collision_count} overlapping pixels.")

        # 1. Base Canvas Initialization: All pixels receive GC_PR_FGD (3)
        trimap = np.full((work_h, work_w), STATE_GC_PR_FGD, dtype=np.uint8)

        # 2. Definite Background Seeds: GC_BGD (0)
        bg_mask = s_bg_work > 0
        trimap[bg_mask] = STATE_GC_BGD

        # 3. Definite Foreground Seeds: GC_FGD (1)
        fg_mask = s_fg_work > 0
        trimap[fg_mask] = STATE_GC_FGD

        # 4. State Verification & Pixel Accounting
        bg_count = int(np.sum(trimap == STATE_GC_BGD))
        fg_count = int(np.sum(trimap == STATE_GC_FGD))
        pr_bg_count = int(np.sum(trimap == STATE_GC_PR_BGD))
        pr_fg_count = int(np.sum(trimap == STATE_GC_PR_FGD))

        total_labeled = bg_count + fg_count + pr_bg_count + pr_fg_count
        assert total_labeled == canvas_pixels, "Incomplete trimap state assignment!"

        # Protocol invariant for C1 and C2: GC_PR_BGD must be strictly zero pixels
        assert pr_bg_count == 0, f"Protocol violation: GC_PR_BGD count ({pr_bg_count}) != 0 in {condition_name}."

        stats: Dict[str, Any] = {
            "condition": condition_name,
            "canvas_pixels": canvas_pixels,
            "gc_bgd_pixels": bg_count,
            "gc_fgd_pixels": fg_count,
            "gc_pr_bgd_pixels": pr_bg_count,
            "gc_pr_fgd_pixels": pr_fg_count,
            "gc_bgd_ratio": round(bg_count / float(canvas_pixels), 4),
            "gc_fgd_ratio": round(fg_count / float(canvas_pixels), 4),
            "gc_pr_bgd_ratio": 0.0,
            "gc_pr_fgd_ratio": round(pr_fg_count / float(canvas_pixels), 4),
            "unlabeled_pixels": 0,
        }

        return trimap, stats
