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
        min_laplacian_variance: float = 22.0,
        min_mean_luminance: float = 18.0,
        max_mean_luminance: float = 242.0,
        min_luminance_contrast: float = 11.0,
        min_foliage_ratio: float = 0.08,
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

        # Scale-normalized working view (max side <= 384 px) prevents high-res 4K photos
        # from being falsely flagged blurry due to pixel-level Laplacian scaling.
        max_dim = max(h, w)
        if max_dim > 384:
            scale = 384.0 / max_dim
            nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            arr_norm = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            arr_norm = arr

        # -------------------------------------------------------------
        # 1. Photographic Quality Assessment
        # -------------------------------------------------------------
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        gray_norm = cv2.cvtColor(arr_norm, cv2.COLOR_RGB2GRAY) if max_dim > 384 else gray
        lap_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        lap_norm = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        lap_var = max(lap_raw, lap_norm) if max_dim > 384 else lap_raw
        mean_lum = float(np.mean(gray))
        std_lum = float(np.std(gray))
        clipped_white_ratio = float(np.mean(gray >= 248))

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
        # 2. Botanical Foliage, Texture & UI/Artifact Rejection
        # -------------------------------------------------------------
        hsv = cv2.cvtColor(arr_norm, cv2.COLOR_RGB2HSV)
        h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Foliage spectrum: green/yellow leaves + necrotic brown lesions
        foliage_mask = (
            ((h_chan >= 18) & (h_chan <= 95) & (s_chan >= 30) & (v_chan >= 25))
            | (
                (h_chan >= 8)
                & (h_chan < 18)
                & (s_chan >= 40)
                & (v_chan >= 25)
                & (v_chan <= 220)
            )
        )
        foliage_ratio = float(np.mean(foliage_mask))

        # Morphological opening filters disconnected random noise speckles
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        contiguous_foliage_mask = (
            cv2.morphologyEx(foliage_mask.astype(np.uint8), cv2.MORPH_OPEN, open_kernel) > 0
        )
        contiguous_foliage_ratio = float(np.mean(contiguous_foliage_mask))

        # Excess Green Index (ExG = 2*G - R - B) globally and inside contiguous leaf region
        r = arr_norm[:, :, 0].astype(np.float32)
        g = arr_norm[:, :, 1].astype(np.float32)
        b = arr_norm[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b
        mean_exg = float(np.mean(exg))
        foliage_exg = float(np.mean(exg[contiguous_foliage_mask])) if np.any(contiguous_foliage_mask) else -99.0
        saturated_ratio = float(np.mean(s_chan >= 30))

        # Eroded foliage interior texture distinguishes real leaves from flat green UI diagrams / JPEG charts
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        eroded_mask = cv2.erode(contiguous_foliage_mask.astype(np.uint8), erode_kernel) > 0
        tex_mask = eroded_mask if np.sum(eroded_mask) >= 50 else contiguous_foliage_mask
        if np.any(tex_mask):
            fol_gray_std = float(np.std(gray_norm[tex_mask]))
            fol_sat_std = float(np.std(s_chan[tex_mask]))
            fol_flat_interior = float(
                np.mean(np.abs(cv2.Laplacian(gray_norm, cv2.CV_32F))[tex_mask] <= 3.0)
            )
        else:
            fol_gray_std = 0.0
            fol_sat_std = 0.0
            fol_flat_interior = 1.0

        diff_h = np.abs(
            arr_norm[:, 1:, :].astype(np.int16) - arr_norm[:, :-1, :].astype(np.int16)
        ).sum(axis=2)
        flat_horiz_ratio = float(np.mean(diff_h <= 2))

        nh_n, nw_n, _ = arr_norm.shape
        edges = cv2.Canny(gray_norm, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=60, minLineLength=min(nh_n, nw_n) // 4, maxLineGap=6
        )
        num_long_lines = len(lines) if lines is not None else 0
        axis_aligned_lines = 0
        if lines is not None:
            for ln in np.asarray(lines).reshape(-1, 4):
                if abs(int(ln[2]) - int(ln[0])) <= 2 or abs(int(ln[3]) - int(ln[1])) <= 2:
                    axis_aligned_lines += 1

        foliage_metrics = {
            "foliage_pixel_ratio": round(foliage_ratio, 4),
            "contiguous_foliage_ratio": round(contiguous_foliage_ratio, 4),
            "mean_excess_green": round(mean_exg, 2),
            "foliage_excess_green": round(foliage_exg, 2),
            "saturated_pixel_ratio": round(saturated_ratio, 4),
            "geometric_line_count": num_long_lines,
            "axis_aligned_line_count": axis_aligned_lines,
            "foliage_saturation_std": round(fol_sat_std, 2),
        }

        non_plant_reasons: List[str] = []
        # Check 1: Insufficient contiguous botanical foliage
        if contiguous_foliage_ratio < 0.05 or (
            foliage_ratio < self.min_foliage_ratio
            and foliage_exg < 5.0
            and mean_exg < self.min_excess_green
        ):
            non_plant_reasons.append(
                f"Foliage coverage ({foliage_ratio * 100:.1f}%) or contiguous foliar structure ({contiguous_foliage_ratio * 100:.1f}%) is below botanical thresholds (minimum: {self.min_foliage_ratio * 100:.1f}%)."
            )

        # Check 2: Flat UI fills, screenshots, charts, and rectilinear architectural graphics
        is_flat_ui = (fol_sat_std < 5.0 and fol_gray_std < 4.0) or (
            flat_horiz_ratio >= 0.55 and (fol_sat_std < 8.5 or fol_gray_std < 6.0)
        )
        is_rectilinear_ui = (
            axis_aligned_lines >= 10
            and (fol_sat_std < 12.0 or flat_horiz_ratio >= 0.35 or fol_flat_interior >= 0.80)
        ) or (
            num_long_lines >= 20
            and ((fol_sat_std < 12.0 and fol_gray_std < 16.0) or foliage_ratio < 0.12)
        )
        if is_flat_ui or is_rectilinear_ui:
            non_plant_reasons.append(
                f"Image exhibits flat digital UI fills or rectilinear edges ({axis_aligned_lines} axis-aligned / {num_long_lines} total lines) lacking natural botanical texture."
            )

        if non_plant_reasons:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="non_plant",
                message=(
                    "The uploaded image does not appear to contain a recognizable plant leaf. "
                    "FloraGuard AI requires a clear photograph of a plant leaf to perform disease diagnosis. "
                    "Non-plant objects (such as buildings, vehicles, screenshots, or charts) cannot be analyzed."
                ),
                rejection_reasons=non_plant_reasons,
                quality_metrics=quality_metrics,
                foliage_metrics=foliage_metrics,
            )

        # Check 3: Severely washed-out overexposed foliage lacking tonal detail
        if mean_lum > 222.0 and clipped_white_ratio > 0.25 and fol_sat_std < 10.0:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="poor_image_quality",
                message=(
                    "The uploaded leaf photograph is overly washed out by bright highlights, obscuring disease lesions. "
                    "Please retake the photo in even shade."
                ),
                rejection_reasons=[
                    f"Severe highlight washout (mean luminance {mean_lum:.1f}, {clipped_white_ratio * 100:.1f}% clipped white pixels)."
                ],
                quality_metrics=quality_metrics,
                foliage_metrics=foliage_metrics,
            )

        # Check 4: Ambiguous low-coverage scene lacking genuine foliar chlorophyll signal
        if contiguous_foliage_ratio < 0.11 and foliage_exg < 8.0:
            return LeafValidationResult(
                is_valid_leaf=False,
                status="leaf_verification_unavailable",
                message=(
                    "Leaf verification could not establish that the input is a suitable plant leaf. "
                    "FloraGuard AI requires a clear photograph of a plant leaf with visible blade and margin."
                ),
                rejection_reasons=[
                    f"Contiguous foliage coverage ({contiguous_foliage_ratio * 100:.1f}%) and botanical green signal are too ambiguous."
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
