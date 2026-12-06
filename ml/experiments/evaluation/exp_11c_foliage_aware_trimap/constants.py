"""
Exp-11C: Frozen Protocol Constants and Thresholds
Governing Framework: Frozen Revision 005 + Addenda 001, 002, and 003.

Strict Scientific Safeguards:
All constants, thresholds, and parameters defined in this module are FROZEN and immutable.
Any modification requires an explicit protocol amendment approved through decision gates.
"""

import cv2

# ==============================================================================
# 1. EXPERIMENT IDENTIFIERS & METADATA
# ==============================================================================
EXPERIMENT_ID = "Exp-11C"
GOVERNING_PROTOCOL = "Frozen Revision 005 + Addenda 001, 002, 003"
PHASE = "Gate_2C2_Pipeline_Implementation"

# Random Number Generator Determinism Policy
RNG_SEED = 42

# Condition Identifiers
COND_C0 = "C0_FROZEN_BASELINE"
COND_C1 = "C1_AUTONOMOUS_CANDIDATE"
COND_C2 = "C2_HUMAN_ASSISTED_DIAGNOSTIC"

# Mandatory Status Labels
LABEL_HUMAN_ASSISTED = "HUMAN_ASSISTED_DIAGNOSTIC"
LABEL_AUTONOMOUS = "AUTONOMOUS_CANDIDATE"
LABEL_FROZEN_BASELINE = "FROZEN_STAGE1B_BASELINE"

# ==============================================================================
# 2. RESOLUTION & SCALING CONVENTIONS
# ==============================================================================
WORKING_MAX_DIMENSION = 512.0
MIN_WORKING_DIMENSION = 16

# Interpolation Flags
INTERPOLATION_IMAGE_DOWNSCALE = cv2.INTER_AREA
INTERPOLATION_IMAGE_UPSCALE = cv2.INTER_LINEAR
INTERPOLATION_MASK_RESAMPLING = cv2.INTER_NEAREST

# ==============================================================================
# 3. GRABCUT TRIMAP STATES & PRECEDENCE (Revision 005 Section 2)
# ==============================================================================
STATE_GC_BGD = int(cv2.GC_BGD)        # 0: Definite Background
STATE_GC_FGD = int(cv2.GC_FGD)        # 1: Definite Foreground
STATE_GC_PR_BGD = int(cv2.GC_PR_BGD)  # 2: Probable Background
STATE_GC_PR_FGD = int(cv2.GC_PR_FGD)  # 3: Probable Foreground

# GrabCut Execution Parameters
GRABCUT_ITERATIONS = 5

# ==============================================================================
# 4. CONDITION C1: AUTONOMOUS CANDIDATE BACKGROUND SEED THRESHOLDS
# ==============================================================================
# Border margin fraction (outer frame)
C1_BORDER_FRAME_FRACTION = 0.05

# Border Foliage Screening Tiers (r_frame = |border ∩ vegetation| / |border|)
C1_TIER1_MAX_RATIO = 0.05  # <= 5%: Passes border audit automatically
C1_TIER2_MAX_RATIO = 0.15  # > 5% and <= 15%: Flagged; requires explicit review
C1_TIER3_THRESHOLD = 0.15  # > 15%: HALT and record TRIMAP_SAFE_BG_UNAVAILABLE

# Candidate Pixel Multi-Cue Screening (within border band)
C1_EXG_MAX_THRESHOLD = -5.0           # ExG(p) < -5.0
C1_HSV_SATURATION_MAX = 0.85          # Saturation(p) < 0.85 (normalized 0..1)
C1_MIN_DIST_FROM_FG_FRACTION = 0.08   # dist(p, S_fg) >= round(0.08 * min(W_work, H_work))
C1_MIN_COMPONENT_AREA_PX = 100        # Must belong to 4-connected component in border >= 100 px

# Quota Gates (Revision 005 Section 3 & Addendum 001 Section 3)
C1_MIN_SEED_QUOTA_FLOOR_PX = 50       # max(50, round(0.005 * W_work * H_work))
C1_MIN_SEED_QUOTA_FRACTION = 0.005
C1_MAX_SEED_DOMINANCE_FRACTION = 0.20 # Cap: <= round(0.20 * W_work * H_work)

# ==============================================================================
# 5. CONDITION C2: HUMAN-ASSISTED SEED CONSTRAINTS (Addendum 003 Section 2)
# ==============================================================================
C2_WORKING_SEED_MIN_PX = 50           # >= 50 working-resolution pixels
C2_WORKING_SEED_MAX_PX = 500          # <= 500 working-resolution pixels
C2_WORKING_CANVAS_MAX_FRACTION = 0.005 # <= 0.5% of working canvas
C2_ALLOWED_COMPONENTS = (1, 2)         # Exactly 1 or 2 connected components

# ==============================================================================
# 6. FOREGROUND SEED GENERATION THRESHOLDS (Revision 005 Section 5)
# ==============================================================================
# Central bounding box fractions
FG_CENTRAL_X_MIN_FRAC = 0.25
FG_CENTRAL_X_MAX_FRAC = 0.75
FG_CENTRAL_Y_MIN_FRAC = 0.25
FG_CENTRAL_Y_MAX_FRAC = 0.75

# Primary Erosion Kernel
FG_EROSION_KERNEL_FRACTION = 0.025
FG_EROSION_KERNEL_MIN_SIZE = 3
FG_PRIMARY_CORE_MIN_AREA_PX = 50      # If sum(eroded_core) >= 50 px, accept

# Fallback Centroid-Disk Parameters
FG_FALLBACK_DISK_RADIUS_PX = 3        # Disk(cx, cy, r=3)
FG_FALLBACK_MIN_AREA_PX = 20          # If |S_disk| >= 20 px, accept

# ==============================================================================
# 7. DIGITAL TOPOLOGY & HOLE INFILLING (Addendum 001, 002, 003)
# ==============================================================================
HOLE_MAX_LCC_AREA_RATIO = 0.10        # |H_j| <= 0.10 * |C_LCC|
NOISE_REMOVAL_MIN_AREA_PX = 100       # Substantial secondary components >= 100 px preserved
NOISE_REMOVAL_MAX_FRAC_OF_TOTAL = 0.01 # Noise: area < 100 AND area / total_fg < 0.01

# Hard Feasibility Coverage Gates (Revision 005 Section 9)
FEASIBILITY_COVERAGE_MIN = 0.02       # Coverage >= 2.0%
FEASIBILITY_COVERAGE_MAX = 0.80       # Coverage <= 80.0%

# Informational Flag Thresholds
FLAG_CENTROID_DIST_NORM_MAX = 0.35    # Centroid distance from image center
FLAG_FRAGMENTED_LCC_RATIO_MIN = 0.70  # LCC area / total FG area
FLAG_HOLE_RATIO_MAX = 0.05            # Total hole area / LCC area

# Acceptance Target Thresholds
TARGET_LESION_RETENTION_RATE = 0.85   # LR_core >= 0.85 (Sample 3)
GATE_BACKGROUND_FPR_MAX = 0.05        # SB-FPR <= 0.05 (Samples 1 & 3)

# ==============================================================================
# 8. FORMAL PROTOCOL HALT CODES
# ==============================================================================
HALT_TRIMAP_SAFE_BG_UNAVAILABLE = "TRIMAP_SAFE_BG_UNAVAILABLE"
HALT_TRIMAP_BG_SEED_DOMINANCE = "TRIMAP_BG_SEED_DOMINANCE"
HALT_TRIMAP_INSUFFICIENT_FG_SEEDS = "TRIMAP_INSUFFICIENT_FG_SEEDS"
HALT_TRIMAP_SEED_COLLISION = "TRIMAP_SEED_COLLISION"

# C2 5-Point Validation Halt Codes (Addendum 003 Section 2)
HALT_SEED_WORKING_AREA_OUT_OF_BOUNDS = "SEED_WORKING_AREA_OUT_OF_BOUNDS"
HALT_SEED_CANVAS_FRACTION_EXCEEDED = "SEED_CANVAS_FRACTION_EXCEEDED"
HALT_SEED_TOPOLOGY_VIOLATION = "SEED_TOPOLOGY_VIOLATION"
HALT_EVALUATION_INVALID_SEED_CONTAMINATION = "EVALUATION_INVALID_SEED_CONTAMINATION"

# Structural Failure Codes
HALT_STRUCTURAL_FAILURE_EMPTY_LCC = "STRUCTURAL_FAILURE_EMPTY_LCC"
HALT_STRUCTURAL_FAILURE_COVERAGE_OUT_OF_BOUNDS = "STRUCTURAL_FAILURE_COVERAGE_OUT_OF_BOUNDS"
