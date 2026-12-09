"""Uncertainty quantification and rejection policy service (Phase 7).

Computes Shannon predictive entropy, top-1 vs. top-2 probability margin, and
maximum predicted probability. Rejects unreliable predictions as `uncertain`
rather than returning misleading disease diagnoses.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..core.config import Settings


class UncertaintyService:
    """Evaluates predictive uncertainty and assigns evidence-validated confidence tiers."""

    def __init__(self, settings: Settings) -> None:
        self.high_confidence_threshold = float(getattr(settings, "high_confidence_threshold", 0.80))
        self.high_entropy_threshold = float(getattr(settings, "high_entropy_threshold", 0.85))
        self.high_margin_threshold = float(getattr(settings, "high_margin_threshold", 0.45))
        self.confidence_threshold = float(settings.confidence_threshold)
        self.entropy_threshold = float(settings.entropy_threshold)
        self.min_margin_threshold = float(settings.min_margin_threshold)
        self.ood_min_logit_gap_mean = float(getattr(settings, "ood_min_logit_gap_mean", 3.20))
        self.ood_max_entropy = float(getattr(settings, "ood_max_entropy", 2.30))
        self.species_mismatch_max_prob = float(getattr(settings, "species_mismatch_max_prob", 0.70))

    def evaluate(
        self,
        probabilities: np.ndarray,
        raw_logits: Optional[np.ndarray] = None,
        top_k_species: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute entropy, margin, shift-invariant OOD logit-gap signal, species agreement, and tier."""
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim != 1 or len(probs) == 0:
            raise ValueError("probabilities must be a non-empty 1D array.")

        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs)

        entropy = float(-np.sum(probs * np.log(probs)))
        sorted_probs = np.sort(probs)[::-1]
        max_prob = float(sorted_probs[0])
        second_prob = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        margin = max(0.0, max_prob - second_prob)

        reasons: List[str] = []
        if max_prob < self.confidence_threshold:
            reasons.append(
                f"Top AI probability ({max_prob:.3f}) is below reliability threshold ({self.confidence_threshold:.2f})."
            )
        if entropy > self.entropy_threshold:
            reasons.append(
                f"Predictive entropy ({entropy:.3f}) exceeds reliability limit ({self.entropy_threshold:.2f})."
            )
        if margin < self.min_margin_threshold:
            reasons.append(
                f"Top-2 probability margin ({margin:.3f}) is below minimum separation ({self.min_margin_threshold:.2f})."
            )

        max_logit: Optional[float] = None
        logit_gap_mean: Optional[float] = None
        energy: Optional[float] = None
        ood_detected = False

        if raw_logits is not None:
            logits_arr = np.asarray(raw_logits, dtype=np.float64)
            max_logit = float(np.max(logits_arr))
            logit_gap_mean = float(max_logit - np.mean(logits_arr))
            lse = float(max_logit + np.log(np.sum(np.exp(logits_arr - max_logit))))
            energy = -lse

            if logit_gap_mean < self.ood_min_logit_gap_mean or entropy > self.ood_max_entropy:
                ood_detected = True
                reasons.append(
                    f"Shift-invariant logit separation (gap {logit_gap_mean:.2f}, entropy {entropy:.2f}) falls outside the in-domain operating envelope (gap >= {self.ood_min_logit_gap_mean:.2f}, entropy <= {self.ood_max_entropy:.2f})."
                )
        elif entropy > self.ood_max_entropy:
            ood_detected = True
            reasons.append(
                f"Predictive entropy ({entropy:.2f}) exceeds OOD ceiling ({self.ood_max_entropy:.2f})."
            )

        species_consistent: Optional[bool] = None
        if top_k_species:
            unique_species = {sp for sp in top_k_species if sp}
            species_consistent = len(unique_species) == 1
            if not species_consistent and (ood_detected or max_prob < self.species_mismatch_max_prob):
                ood_detected = True
                reasons.append(
                    f"Top-3 candidates span {len(unique_species)} different plant species ({', '.join(sorted(unique_species))}) below {self.species_mismatch_max_prob:.0%} confidence, indicating possible unsupported species or background interference."
                )

        is_uncertain = len(reasons) > 0
        if ood_detected:
            confidence_tier = "ood_unreliable"
        elif is_uncertain:
            confidence_tier = "low"
        elif (
            max_prob >= self.high_confidence_threshold
            and entropy <= self.high_entropy_threshold
            and margin >= self.high_margin_threshold
        ):
            confidence_tier = "high"
        else:
            confidence_tier = "moderate"

        return {
            "entropy": round(entropy, 6),
            "margin": round(margin, 6),
            "max_probability": round(max_prob, 6),
            "is_uncertain": is_uncertain,
            "confidence_tier": confidence_tier,
            "ood_detected": ood_detected,
            "max_logit": round(max_logit, 4) if max_logit is not None else None,
            "logit_gap_mean": round(logit_gap_mean, 4) if logit_gap_mean is not None else None,
            "energy": round(energy, 4) if energy is not None else None,
            "species_consistent": species_consistent,
            "rejection_reasons": reasons,
        }
