"""Leaf image quality assessment and non-plant rejection service.

Enforces:
  1. Image Quality Verification (rejects blurry, pitch-dark, blown-out, or flat images as `poor_quality`).
  2. Botanical Foliage & Morphology Verification (rejects buildings, vehicles, screenshots, furniture,
     and random non-plant objects as `non_plant`).
  3. Never converts a non-plant or poor-quality image into a plant disease diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal
import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LeafValidationResult:
    """Outcome of pre-inference image quality and leaf validation."""

    is_valid_leaf: bool
    status: Literal["valid", "poor_image_quality", "non_plant", "leaf_verification_unavailable"]
    message: str | None
    rejection_reasons: List[str]
    quality_metrics: Dict[str, Any]
    foliage_metrics: Dict[str, Any]


class LeafValidationService:
    """Validates image suitability and confirms genuine plant leaf presence before ML inference."""

    def __init__(
        self,
        min_laplacian_variance: float = 35.0,
        min_mean_luminance: float = 18.0,
        max_mean_luminance: float = 242.0,
        min_luminance_contrast: float = 14.0,
        min_foliage_ratio: float = 0.12,
        min_excess_green: float = 1.5,
    ) -> None:
        self.min_lap_var = min_laplacian_variance
        self.min_lum = min_mean_luminance
        self.max_lum = max_mean_luminance
        self.min_contrast = min_luminance_contrast
        self.min_foliage_ratio = min_foliage_ratio
        self.min_excess_green = min_excess_green

    def validate_image(self, rgb_image: Image.Image) -> LeafValidationResult:
        """Inspect image for photographic quality and botanical leaf features."""
        arr = np.array(rgb_image.convert("RGB"))
        h, w, _ = arr.shape

        # -------------------------------------------------------------
        # 1. Photographic Quality Assessment
        # -------------------------------------------------------------
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_lum = float(np.mean(gray))
        std_lum = float(np.std(gray))

        quality_reasons: List[str] = []
        if lap_var < self.min_lap_var:
            quality_reasons.append(
                f"Image sharpness ({lap_var:.1f}) is below minimum diagnosis threshold ({self.min_lap_var:.1f}). Image is blurry or out of focus."
            )
        if mean_lum < self.min_lum:
            quality_reasons.append(
                f"Mean brightness ({mean_lum:.1f}) is too dark for pathology inspection (minimum: {self.min_lum:.1f})."
            )
        elif mean_lum > self.max_lum:
            quality_reasons.append(
                f"Mean brightness ({mean_lum:.1f}) is overexposed or washed out (maximum: {self.max_lum:.1f})."
            )
        if std_lum < self.min_contrast:
            quality_reasons.append(
                f"Image contrast ({std_lum:.1f}) is too low (minimum: {self.min_contrast:.1f}). Insufficient dynamic range to distinguish lesion margins."
            )

        quality_metrics = {
            "laplacian_variance": round(lap_var, 2),
            "mean_luminance": round(mean_lum, 2),
            "contrast_std": round(std_lum, 2),
            "dimensions": f"{w}x{h}",
        }

        if quality_reasons:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="poor_image_quality",
                message=(
                    "The uploaded image is too blurry, dark, or low in contrast for reliable plant leaf diagnosis. "
                    "Please capture a sharp, clearly focused, and evenly lit photograph of the leaf."
                ),
                rejection_reasons=quality_reasons,
                quality_metrics=quality_metrics,
                foliage_metrics={},
            )

        # -------------------------------------------------------------
        # 2. Botanical Foliage & Structural Morphology Assessment
        # -------------------------------------------------------------
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Foliage spectrum: green/yellow leaves + necrotic brown lesions
        foliage_mask = (
            ((h_chan >= 20) & (h_chan <= 95) & (s_chan >= 35) & (v_chan >= 30))
            | (
                (h_chan >= 10)
                & (h_chan < 20)
                & (s_chan >= 45)
                & (v_chan >= 30)
                & (v_chan <= 210)
            )
        )
        foliage_ratio = float(np.mean(foliage_mask))

        # Morphological opening to filter disconnected random noise speckles
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        contiguous_foliage_mask = cv2.morphologyEx(
            foliage_mask.astype(np.uint8), cv2.MORPH_OPEN, open_kernel
        )
        contiguous_foliage_ratio = float(np.mean(contiguous_foliage_mask > 0))

        # Excess Green Index (ExG = 2*G - R - B)
        r = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        b = arr[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b
        mean_exg = float(np.mean(exg))
        saturated_ratio = float(np.mean(s_chan >= 35))

        # Detect straight architectural / geometric lines (buildings, screens, furniture)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=80, minLineLength=min(h, w) // 4, maxLineGap=10
        )
        num_long_lines = len(lines) if lines is not None else 0

        foliage_metrics = {
            "foliage_pixel_ratio": round(foliage_ratio, 4),
            "contiguous_foliage_ratio": round(contiguous_foliage_ratio, 4),
            "mean_excess_green": round(mean_exg, 2),
            "saturated_pixel_ratio": round(saturated_ratio, 4),
            "geometric_line_count": num_long_lines,
        }

        non_plant_reasons: List[str] = []
        # Check 1: Insufficient foliage/chlorophyll pigment or fragmented noise speckles
        if (
            (foliage_ratio < self.min_foliage_ratio and mean_exg < self.min_excess_green)
            or contiguous_foliage_ratio < 0.05
        ):
            non_plant_reasons.append(
                f"Foliage coverage ({foliage_ratio * 100:.1f}%) or contiguous foliar structure ({contiguous_foliage_ratio * 100:.1f}%) is below botanical thresholds (minimum: {self.min_foliage_ratio * 100:.1f}%)."
            )

        # Check 2: High concentration of rectilinear man-made lines and low foliage
        if num_long_lines >= 30 and foliage_ratio < 0.20:
            non_plant_reasons.append(
                f"Image contains prominent rectilinear architectural or screen edges ({num_long_lines} lines) and lacks dominant plant foliage."
            )

        if non_plant_reasons:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="non_plant",
                message=(
                    "The uploaded image does not appear to contain a recognizable plant leaf. "
                    "FloraGuard AI requires a clear photograph of a plant leaf to perform disease diagnosis. "
                    "Non-plant objects (such as buildings, vehicles, screenshots, or furniture) cannot be analyzed."
                ),
                rejection_reasons=non_plant_reasons,
                quality_metrics=quality_metrics,
                foliage_metrics=foliage_metrics,
            )

        # Check 3: Ambiguous or borderline plant tissue lacking validated leaf detector verification
        if 0.10 <= foliage_ratio < 0.22 and mean_exg < 4.0:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="leaf_verification_unavailable",
                message=(
                    "Leaf verification could not establish that the input is a suitable plant leaf. "
                    "FloraGuard AI requires a clear photograph of a plant leaf with visible blade and margin. "
                    "A dedicated leaf detection model is required to verify ambiguous samples."
                ),
                rejection_reasons=[
                    f"Foliage coverage ({foliage_ratio * 100:.1f}%) and vegetative structure are ambiguous. "
                    "No local deep-learning leaf detector is available to verify leaf segmentation."
                ],
                quality_metrics=quality_metrics,
                foliage_metrics=foliage_metrics,
            )

        return LeafValidationResult(
            is_valid_leaf=True,
            status="valid",
            message=None,
            rejection_reasons=[],
            quality_metrics=quality_metrics,
            foliage_metrics=foliage_metrics,
        )
