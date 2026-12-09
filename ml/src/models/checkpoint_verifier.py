"""Lightweight inference-safe checkpoint verification and softmax helpers.

Keeps FastAPI serving startup decoupled from offline training/evaluation
libraries such as pandas, scikit-learn, and matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature scaling."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.maximum(np.sum(exp_vals, axis=1, keepdims=True), 1e-12)


def verify_trained_checkpoint(
    checkpoint_path: Path,
    expected_arch: str,
) -> Dict[str, Any]:
    """Verify that a checkpoint exists, loads cleanly, and represents a genuinely trained model."""
    if not checkpoint_path.exists():
        return {
            "architecture_name": expected_arch,
            "checkpoint_path": str(checkpoint_path),
            "exists": False,
            "valid_trained_checkpoint": False,
            "reason": "Trained checkpoint file not found (Phase 4 training has not been executed for this model).",
            "file_size_mb": None,
            "epoch": None,
            "best_val_macro_f1": None,
        }

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        required = {"model_state_dict", "class_names", "architecture_name", "epoch"}
        missing = required - set(ckpt.keys())
        if missing:
            return {
                "architecture_name": expected_arch,
                "checkpoint_path": str(checkpoint_path),
                "exists": True,
                "valid_trained_checkpoint": False,
                "reason": f"Checkpoint missing required keys: {sorted(missing)}",
                "file_size_mb": round(checkpoint_path.stat().st_size / (1024**2), 3),
                "epoch": None,
                "best_val_macro_f1": None,
            }

        epoch = int(ckpt.get("epoch", 0))
        is_trained = bool(ckpt.get("is_trained", epoch >= 1))
        if not is_trained or epoch < 1:
            return {
                "architecture_name": expected_arch,
                "checkpoint_path": str(checkpoint_path),
                "exists": True,
                "valid_trained_checkpoint": False,
                "reason": "Checkpoint is marked untrained (epoch < 1); refusing to evaluate as a trained model.",
                "file_size_mb": round(checkpoint_path.stat().st_size / (1024**2), 3),
                "epoch": epoch,
                "best_val_macro_f1": None,
            }

        return {
            "architecture_name": str(ckpt["architecture_name"]),
            "checkpoint_path": str(checkpoint_path),
            "exists": True,
            "valid_trained_checkpoint": True,
            "reason": "Verified trained checkpoint.",
            "file_size_mb": round(checkpoint_path.stat().st_size / (1024**2), 3),
            "epoch": epoch,
            "best_val_macro_f1": ckpt.get("best_val_macro_f1"),
            "num_classes": len(ckpt["class_names"]),
            "class_names": ckpt["class_names"],
        }
    except Exception as exc:
        return {
            "architecture_name": expected_arch,
            "checkpoint_path": str(checkpoint_path),
            "exists": True,
            "valid_trained_checkpoint": False,
            "reason": f"Checkpoint failed integrity load: {exc}",
            "file_size_mb": round(checkpoint_path.stat().st_size / (1024**2), 3),
            "epoch": None,
            "best_val_macro_f1": None,
        }
