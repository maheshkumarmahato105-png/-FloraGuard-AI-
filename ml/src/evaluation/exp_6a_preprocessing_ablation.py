"""Experiment Exp-6A: Letterbox Padding & Dynamic Preprocessing Ablation.

Evaluates the frozen AgriVision-CNN checkpoint across 4 test-time preprocessing variants
on the exact same 2,554 mapped PlantDoc images:
  1. Baseline: Constant Letterbox Padding (fill: [124, 116, 104])
  2. Variant 1: Reflection Padding (cv2.BORDER_REFLECT)
  3. Variant 2: Edge Clamping (cv2.BORDER_REPLICATE)
  4. Variant 3: Center Crop without Padding (rescale shorter side to 224, center crop)

Safeguards:
  - Model weights frozen (torch.no_grad(), model.eval()).
  - Identical RGB conversion, normalization, labels, class mappings, and device across all variants.
  - Paired per-image statistical comparisons (flips, agreement, contingency, McNemar).
  - PlantVillage test set (8,123 images) evaluated with Baseline vs Best Variant for regression check.
  - Visual comparison artifact highlighting crop truncation of leaves/lesions.
  - All artifacts saved to a dedicated isolated directory:
    ml/experiments/evaluation/exp_6a_preprocessing_ablation/
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import PROJECT_ROOT, load_class_mapping, load_dataset_config
from evaluation.calibration import softmax_numpy
from evaluation.external_validation import audit_external_plantdoc_coverage
from evaluation.metrics import compute_multiclass_metrics
from models import create_model
from preprocess import safe_load_rgb

OUTPUT_DIR = PROJECT_ROOT / "ml" / "experiments" / "evaluation" / "exp_6a_preprocessing_ablation"
SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. PREPROCESSING VARIANTS IMPLEMENTATION (PIL -> PIL 224x224)
# ==============================================================================

def transform_baseline_constant(img: Image.Image, target_size=(224, 224), fill_rgb=(124, 116, 104)) -> Image.Image:
    """Baseline: Aspect-ratio preserving resize + constant padding [124, 116, 104]."""
    rgb = img.convert("RGB")
    target_w, target_h = target_size
    orig_w, orig_h = rgb.size
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

    canvas = Image.new("RGB", (target_w, target_h), color=tuple(fill_rgb))
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))
    return canvas


def transform_variant1_reflect(img: Image.Image, target_size=(224, 224)) -> Image.Image:
    """Variant 1: Aspect-ratio preserving resize + reflection padding."""
    rgb = img.convert("RGB")
    target_w, target_h = target_size
    orig_w, orig_h = rgb.size
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

    arr = np.array(resized)
    pt = (target_h - new_h) // 2
    pb = target_h - new_h - pt
    pl = (target_w - new_w) // 2
    pr = target_w - new_w - pl
    padded = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    return Image.fromarray(padded)


def transform_variant2_edge(img: Image.Image, target_size=(224, 224)) -> Image.Image:
    """Variant 2: Aspect-ratio preserving resize + edge pixel replication / clamping."""
    rgb = img.convert("RGB")
    target_w, target_h = target_size
    orig_w, orig_h = rgb.size
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

    arr = np.array(resized)
    pt = (target_h - new_h) // 2
    pb = target_h - new_h - pt
    pl = (target_w - new_w) // 2
    pr = target_w - new_w - pl
    padded = cv2.copyMakeBorder(arr, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return Image.fromarray(padded)


def transform_variant3_crop(img: Image.Image, target_size=(224, 224)) -> Image.Image:
    """Variant 3: Scale shorter side to 224, then extract central 224x224 crop (zero padding)."""
    rgb = img.convert("RGB")
    target_w, target_h = target_size
    orig_w, orig_h = rgb.size
    scale = max(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(target_w, int(round(orig_w * scale)))
    new_h = max(target_h, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


# Wrappers combining with ToTensor and Normalize
class CustomPreprocessedDataset(Dataset):
    """Dataset applying a specific PIL transform then ToTensor and Normalize."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        class_to_idx: Dict[str, int],
        pil_transform_fn: Callable[[Image.Image], Image.Image],
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.pil_transform_fn = pil_transform_fn
        self.project_root = Path(project_root)
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        paths = []
        labels = []
        for _, row in self.dataframe.iterrows():
            cls_name = str(row["canonical_class"]).strip()
            rel_path = str(row["image_path"]).strip()
            p = Path(rel_path)
            full_p = p if p.is_absolute() else (self.project_root / p)
            paths.append(full_p)
            labels.append(self.class_to_idx[cls_name])

        self.paths = paths
        self.labels = labels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        raw_img = safe_load_rgb(self.paths[idx])
        proc_img = self.pil_transform_fn(raw_img)
        tensor = self.tensor_transform(proc_img)
        return tensor, self.labels[idx]


# ==============================================================================
# 2. INFERENCE RUNNER
# ==============================================================================

@torch.no_grad()
def run_variant_inference(
    model: nn.Module,
    dataset: CustomPreprocessedDataset,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute batched inference returning (logits, probs, preds, confs)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_logits = []

    for images, _ in loader:
        logits = model(images.to(device))
        all_logits.append(logits.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = softmax_numpy(logits_np, temperature=1.0)
    preds_np = np.argmax(probs_np, axis=1)
    confs_np = np.max(probs_np, axis=1)
    return logits_np, probs_np, preds_np, confs_np


# ==============================================================================
# 3. PAIRED COMPARISON & STATISTICAL TESTS
# ==============================================================================

def analyze_paired_difference(
    baseline_correct: np.ndarray,
    variant_correct: np.ndarray,
    baseline_preds: np.ndarray,
    variant_preds: np.ndarray,
) -> Dict[str, Any]:
    """Calculate contingency table, net flips, agreement, and McNemar test."""
    # Contingency Table:
    #                 Variant Correct    Variant Incorrect
    # Base Correct         n11                 n10
    # Base Incorrect       n01                 n00
    n11 = int(np.sum((baseline_correct == 1) & (variant_correct == 1)))
    n10 = int(np.sum((baseline_correct == 1) & (variant_correct == 0)))  # Regression
    n01 = int(np.sum((baseline_correct == 0) & (variant_correct == 1)))  # Gain
    n00 = int(np.sum((baseline_correct == 0) & (variant_correct == 0)))

    net_flips = n01 - n10
    agreement_rate = float(np.mean(baseline_preds == variant_preds))

    # McNemar test with continuity correction
    b, c = n01, n10
    if (b + c) > 0:
        mcnemar_stat = float(((abs(b - c) - 1.0) ** 2) / (b + c))
        # 1 degree of freedom chi-squared p-value approximation via survival function
        from scipy.stats import chi2
        p_val = float(chi2.sf(mcnemar_stat, df=1))
    else:
        mcnemar_stat = 0.0
        p_val = 1.0

    return {
        "contingency_matrix": [[n00, n01], [n10, n11]],
        "gain_incorrect_to_correct": n01,
        "loss_correct_to_incorrect": n10,
        "net_gain": net_flips,
        "agreement_rate": round(agreement_rate * 100.0, 2),
        "mcnemar_chi2": round(mcnemar_stat, 4),
        "mcnemar_p_value": float(f"{p_val:.6e}"),
        "statistically_significant": bool(p_val < 0.05),
    }


# ==============================================================================
# 4. VISUALIZATION ARTIFACT BUILDERS
# ==============================================================================

def generate_visual_ablation_sheet(
    sample_rows: pd.DataFrame,
    class_names: List[str],
    variant_preds_dict: Dict[str, np.ndarray],
    variant_confs_dict: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Generate side-by-side comparison of 10 samples across all 4 variants,

    highlighting crop truncation of leaves and disease symptoms.
    """
    n_samples = len(sample_rows)
    fig, axes = plt.subplots(n_samples, 5, figsize=(22, n_samples * 3.4), dpi=140, facecolor="#0a0f0c")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.02, hspace=0.38, wspace=0.18)

    col_titles = [
        "Raw Image (Original Aspect Ratio)",
        "Baseline: Constant Pad [124,116,104]",
        "Variant 1: Reflection Padding",
        "Variant 2: Edge Clamping",
        "Variant 3: Center Crop (May Truncate)",
    ]

    transforms_list = [
        ("Baseline", transform_baseline_constant),
        ("Reflect", transform_variant1_reflect),
        ("Edge", transform_variant2_edge),
        ("CenterCrop", transform_variant3_crop),
    ]

    for i in range(n_samples):
        row = sample_rows.iloc[i]
        orig_idx = int(row["sample_index"])
        img_p = PROJECT_ROOT / row["image_path"]
        raw_img = safe_load_rgb(img_p)
        orig_w, orig_h = raw_img.size
        true_cls = str(row["true_label"])

        # Col 0: Raw
        ax_raw = axes[i, 0]
        ax_raw.imshow(raw_img)
        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        for spine in ax_raw.spines.values():
            spine.set_color("#64748b")
            spine.set_linewidth(1.5)
        ax_raw.set_title(
            f"#{i+1:02d} | Orig: {orig_w}×{orig_h} (AR:{orig_w/orig_h:.2f})\nTruth: {true_cls}",
            color="#e2e8f0", fontsize=8.2, loc="left", pad=3,
        )

        # Cols 1-4: Variants
        for v_idx, (v_name, v_fn) in enumerate(transforms_list):
            ax = axes[i, v_idx + 1]
            proc_img = v_fn(raw_img)
            pred_idx = variant_preds_dict[v_name][orig_idx]
            conf = variant_confs_dict[v_name][orig_idx] * 100.0
            pred_cls = class_names[pred_idx]
            is_correct = (pred_cls == true_cls)

            ax.imshow(proc_img)
            ax.set_xticks([])
            ax.set_yticks([])

            # Highlight center crop with dashed border indicating spatial cropping
            border_color = "#34d399" if is_correct else "#f87171"
            for spine in ax.spines.values():
                spine.set_color(border_color)
                spine.set_linewidth(2.0)
                if v_name == "CenterCrop":
                    spine.set_linestyle("--")

            status_str = "CORRECT" if is_correct else "ERROR"
            ax.set_title(
                f"{v_name}: {status_str}\nPred: {pred_cls} ({conf:.1f}%)",
                color=border_color, fontsize=8.0, loc="left", pad=3,
            )

    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].text(
            0.5, 1.30, title,
            transform=axes[0, c_idx].transAxes,
            ha="center", va="bottom",
            color="#38bdf8", fontsize=10.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#131d16", edgecolor="#2d3d30"),
        )

    plt.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def generate_ablation_dashboard(
    metrics_dict: Dict[str, Any],
    paired_dict: Dict[str, Any],
    pv_check: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render comprehensive comparative dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=140, facecolor="#0e1410")
    plt.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.08, hspace=0.32, wspace=0.25)
    fig.suptitle("Experiment Exp-6A: Preprocessing Ablation Performance & Sensitivity Dashboard",
                 color="#f8fafc", fontsize=15, fontweight="bold", y=0.97)

    variants = ["Baseline", "Reflect", "Edge", "CenterCrop"]
    colors = ["#94a3b8", "#38bdf8", "#818cf8", "#f59e0b"]

    def style_sub(ax, title, xlabel, ylabel):
        ax.set_facecolor("#131d16")
        ax.set_title(title, color="#f1f5f9", fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.5)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.5)
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.35, color="#1e2920")
        for spine in ax.spines.values():
            spine.set_color("#2d3d30")

    # 1. Accuracy & Macro-F1 Comparison on PlantDoc
    ax1 = axes[0, 0]
    style_sub(ax1, "PlantDoc Evaluation: Accuracy & Macro-F1", "Preprocessing Variant", "Score (%)")
    x = np.arange(len(variants))
    w = 0.35
    accs = [metrics_dict[v]["accuracy"] * 100.0 for v in variants]
    f1s = [metrics_dict[v]["macro_f1"] * 100.0 for v in variants]

    rects1 = ax1.bar(x - w/2, accs, w, label="Accuracy (%)", color="#10b981", alpha=0.85)
    rects2 = ax1.bar(x + w/2, f1s, w, label="Macro-F1 (%)", color="#38bdf8", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants)
    ax1.set_ylim(0, max(max(accs), max(f1s)) * 1.35)
    ax1.legend(facecolor="#1a261d", edgecolor="#2d3d30", labelcolor="#e2e8f0", fontsize=8.5)

    for rect in rects1:
        h = rect.get_height()
        ax1.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     color="#10b981", fontsize=8.5, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax1.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     color="#38bdf8", fontsize=8.5, fontweight="bold")

    # 2. Plant Species Recognition Rate
    ax2 = axes[0, 1]
    style_sub(ax2, "Crop Species Identification Rate", "Preprocessing Variant", "Species Match Rate (%)")
    species_matches = [metrics_dict[v]["species_match_rate"] for v in variants]
    bars = ax2.bar(variants, species_matches, color=colors, alpha=0.85, width=0.55)
    ax2.set_ylim(0, 45)
    ax2.axhline(species_matches[0], color="#94a3b8", linestyle="--", alpha=0.7, label=f"Baseline ({species_matches[0]:.1f}%)")
    for b in bars:
        h = b.get_height()
        ax2.annotate(f"{h:.2f}%", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     color="#f8fafc", fontsize=9, fontweight="bold")
    ax2.legend(facecolor="#1a261d", edgecolor="#2d3d30", labelcolor="#e2e8f0", fontsize=8.5)

    # 3. Paired Net Prediction Flips vs Baseline
    ax3 = axes[1, 0]
    style_sub(ax3, "Paired Prediction Flips Relative to Baseline", "Candidate Variant", "Image Count")
    cand_variants = ["Reflect", "Edge", "CenterCrop"]
    gains = [paired_dict[v]["gain_incorrect_to_correct"] for v in cand_variants]
    losses = [paired_dict[v]["loss_correct_to_incorrect"] for v in cand_variants]
    net_flips = [paired_dict[v]["net_gain"] for v in cand_variants]

    x3 = np.arange(len(cand_variants))
    w3 = 0.26
    ax3.bar(x3 - w3, gains, w3, label="Gains (Incorrect → Correct)", color="#34d399", alpha=0.85)
    ax3.bar(x3, losses, w3, label="Losses (Correct → Incorrect)", color="#f87171", alpha=0.85)
    ax3.bar(x3 + w3, net_flips, w3, label="Net Flipped Gain", color="#fbbf24", alpha=0.85)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cand_variants)
    ax3.axhline(0, color="#64748b", linewidth=1.0)
    ax3.legend(facecolor="#1a261d", edgecolor="#2d3d30", labelcolor="#e2e8f0", fontsize=8.5)

    # 4. In-Domain PlantVillage Regression Check
    ax4 = axes[1, 1]
    style_sub(ax4, "In-Domain PlantVillage Regression Check (8,123 Test Images)", "Dataset / Condition", "Accuracy (%)")
    pv_labels = ["PlantVillage: Baseline", f"PlantVillage: {pv_check['best_variant']} Candidate"]
    pv_accs = [pv_check["baseline_acc"] * 100.0, pv_check["best_variant_acc"] * 100.0]
    pv_bars = ax4.bar(pv_labels, pv_accs, color=["#10b981", "#38bdf8"], alpha=0.85, width=0.45)
    ax4.set_ylim(95, 100.5)
    for b in pv_bars:
        h = b.get_height()
        ax4.annotate(f"{h:.3f}%", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax4.text(0.5, 0.15,
             f"PlantVillage Delta: {pv_check['delta_pct']:+.3f}%\nPlantDoc Delta: {pv_check['plantdoc_delta_pct']:+.2f}%\nConclusion: {pv_check['conclusion']}",
             transform=ax4.transAxes, ha="center", va="center",
             color="#f1f5f9", fontsize=9.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#1f2e23", edgecolor="#2d3d30"))

    plt.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


# ==============================================================================
# 5. MASTER EXPERIMENT RUNNER
# ==============================================================================

def run_exp_6a_ablation():
    print("=" * 76, flush=True)
    print("FLORAGUARD AI — EXPERIMENT EXP-6A: PREPROCESSING ABLATION AUDIT", flush=True)
    print("=" * 76, flush=True)

    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Device and Model Initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    ckpt_path = PROJECT_ROOT / "ml" / "experiments" / "checkpoints" / "exp_a_agrivision_cnn" / "best_model.pth"
    print(f"Loading frozen checkpoint: {ckpt_path}...", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = list(ckpt["class_names"])
    num_classes = len(class_names)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    model = create_model("agrivision_cnn", num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(device)
    print(f"Verified model ready ({num_classes} classes, epoch {ckpt.get('epoch', 'N/A')}). Weights frozen.", flush=True)

    # 2. Dataset Preparation
    manifest_file = PROJECT_ROOT / "ml" / "data" / "metadata" / "split_manifest.csv"
    split_df = pd.read_csv(manifest_file, low_memory=False)
    dataset_config = load_dataset_config()
    class_mapping = load_class_mapping(dataset_config)

    print("Auditing mapped PlantDoc subset...", flush=True)
    audit = audit_external_plantdoc_coverage(split_df, class_names, class_mapping)
    mapped_df = audit["mapped_dataframe"]
    total_samples = len(mapped_df)
    assert total_samples == 2554, f"Expected 2554 mapped images, got {total_samples}"
    print(f"Confirmed exact evaluation cohort: {total_samples} mapped PlantDoc images across {mapped_df['canonical_class'].nunique()} classes.", flush=True)

    # Ground truth targets
    y_true = np.array([class_to_idx[str(c)] for c in mapped_df["canonical_class"]], dtype=np.int64)

    # 3. Preprocessing Variants Definitions
    variants_defs = [
        ("Baseline", transform_baseline_constant),
        ("Reflect", transform_variant1_reflect),
        ("Edge", transform_variant2_edge),
        ("CenterCrop", transform_variant3_crop),
    ]

    predictions_by_variant: Dict[str, np.ndarray] = {}
    confs_by_variant: Dict[str, np.ndarray] = {}
    probs_by_variant: Dict[str, np.ndarray] = {}
    metrics_summary: Dict[str, Any] = {}

    print("\n--- Executing Inference across 4 Preprocessing Variants ---", flush=True)
    for name, fn in variants_defs:
        t_start = time.perf_counter()
        ds = CustomPreprocessedDataset(mapped_df, class_to_idx, fn, project_root=PROJECT_ROOT)
        logits, probs, preds, confs = run_variant_inference(model, ds, device, batch_size=32)
        elapsed = time.perf_counter() - t_start

        predictions_by_variant[name] = preds
        confs_by_variant[name] = confs
        probs_by_variant[name] = probs

        # Metrics
        m = compute_multiclass_metrics(y_true, preds, probs, class_names)
        acc = m["accuracy"]
        macro_f1 = m["macro_f1"]
        mean_conf = float(np.mean(confs))
        high_conf_err = float(np.mean((preds != y_true) & (confs >= 0.90))) * 100.0

        # Species match rate
        true_species = [class_names[t].split("__")[0] for t in y_true]
        pred_species = [class_names[p].split("__")[0] for p in preds]
        species_acc = float(np.mean([ts == ps for ts, ps in zip(true_species, pred_species)])) * 100.0

        metrics_summary[name] = {
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
            "top3_accuracy": m.get("top3_accuracy"),
            "macro_precision": m.get("macro_precision"),
            "macro_recall": m.get("macro_recall"),
            "cohens_kappa": m.get("cohens_kappa"),
            "matthews_corrcoef": m.get("matthews_corrcoef"),
            "mean_confidence": round(mean_conf, 4),
            "high_confidence_error_pct": round(high_conf_err, 2),
            "species_match_rate": round(species_acc, 2),
            "inference_time_sec": round(elapsed, 2),
            "throughput_img_sec": round(total_samples / max(elapsed, 0.001), 1),
            "per_class": m.get("per_class", {}),
        }

        print(f"[{name:<10}] Acc: {acc*100:5.2f}% | Macro-F1: {macro_f1*100:5.2f}% | Species Match: {species_acc:5.2f}% | Mean Conf: {mean_conf*100:4.1f}% | Time: {elapsed:.2f}s", flush=True)

    # 4. Paired Comparisons vs Baseline
    paired_analysis: Dict[str, Any] = {}
    baseline_correct = (predictions_by_variant["Baseline"] == y_true).astype(int)

    for cand_name in ["Reflect", "Edge", "CenterCrop"]:
        cand_correct = (predictions_by_variant[cand_name] == y_true).astype(int)
        paired = analyze_paired_difference(
            baseline_correct=baseline_correct,
            variant_correct=cand_correct,
            baseline_preds=predictions_by_variant["Baseline"],
            variant_preds=predictions_by_variant[cand_name],
        )
        paired_analysis[cand_name] = paired
        print(f"Paired vs {cand_name:<10}: Gains={paired['gain_incorrect_to_correct']}, Losses={paired['loss_correct_to_incorrect']}, Net Gain={paired['net_gain']:+d}, Agreement={paired['agreement_rate']}%", flush=True)

    # 5. Save Paired Predictions CSV
    paired_df = pd.DataFrame({
        "sample_index": np.arange(total_samples),
        "image_path": mapped_df["image_path"],
        "true_label": [class_names[t] for t in y_true],
        "pred_baseline": [class_names[p] for p in predictions_by_variant["Baseline"]],
        "conf_baseline": confs_by_variant["Baseline"].round(4),
        "correct_baseline": (predictions_by_variant["Baseline"] == y_true),
        "pred_reflect": [class_names[p] for p in predictions_by_variant["Reflect"]],
        "conf_reflect": confs_by_variant["Reflect"].round(4),
        "correct_reflect": (predictions_by_variant["Reflect"] == y_true),
        "pred_edge": [class_names[p] for p in predictions_by_variant["Edge"]],
        "conf_edge": confs_by_variant["Edge"].round(4),
        "correct_edge": (predictions_by_variant["Edge"] == y_true),
        "pred_centercrop": [class_names[p] for p in predictions_by_variant["CenterCrop"]],
        "conf_centercrop": confs_by_variant["CenterCrop"].round(4),
        "correct_centercrop": (predictions_by_variant["CenterCrop"] == y_true),
    })
    paired_csv_path = OUTPUT_DIR / "paired_predictions.csv"
    paired_df.to_csv(paired_csv_path, index=False)
    print(f"Saved paired prediction records: {paired_csv_path}", flush=True)

    # 6. Save Per-Class Comparison CSV
    per_class_rows = []
    present_class_indices = sorted(set(y_true.tolist()))
    for idx in present_class_indices:
        cls_name = class_names[idx]
        row_dict = {"canonical_class": cls_name}
        for name in ["Baseline", "Reflect", "Edge", "CenterCrop"]:
            pc_list = metrics_summary[name]["per_class"]
            pc_dict = {item["class_name"]: item for item in pc_list} if isinstance(pc_list, list) else pc_list
            cls_m = pc_dict.get(cls_name, {})
            rec = cls_m.get("recall")
            f1 = cls_m.get("f1_score")
            row_dict[f"{name}_accuracy"] = round(float(rec) * 100.0, 2) if rec is not None else 0.0
            row_dict[f"{name}_f1"] = round(float(f1) * 100.0, 2) if f1 is not None else 0.0
            row_dict["support"] = int(cls_m.get("support", 0))
        per_class_rows.append(row_dict)

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_csv_path = OUTPUT_DIR / "per_class_comparison.csv"
    per_class_df.to_csv(per_class_csv_path, index=False)
    print(f"Saved per-class comparison table: {per_class_csv_path}", flush=True)

    # 7. Identify Best Variant and Evaluate PlantVillage Test Split (Regression Check)
    # Determine best variant by PlantDoc Macro-F1 / Accuracy
    cand_f1s = {v: metrics_summary[v]["macro_f1"] for v in ["Reflect", "Edge", "CenterCrop"]}
    best_candidate_name = max(cand_f1s, key=cand_f1s.get)
    best_fn = dict(variants_defs)[best_candidate_name]

    print(f"\n--- In-Domain PlantVillage Test Set Regression Check (8,123 Images) ---", flush=True)
    pv_test_df = split_df[split_df["assigned_split"] == "test"].reset_index(drop=True)
    pv_y_true = np.array([class_to_idx[str(c)] for c in pv_test_df["canonical_class"]], dtype=np.int64)

    # Run Baseline on PlantVillage Test
    print("Evaluating Baseline on PlantVillage test set...", flush=True)
    pv_ds_base = CustomPreprocessedDataset(pv_test_df, class_to_idx, transform_baseline_constant, project_root=PROJECT_ROOT)
    _, _, pv_preds_base, _ = run_variant_inference(model, pv_ds_base, device, batch_size=32)
    pv_acc_base = float(np.mean(pv_preds_base == pv_y_true))

    # Run Best Candidate on PlantVillage Test
    print(f"Evaluating Best Candidate ({best_candidate_name}) on PlantVillage test set...", flush=True)
    pv_ds_best = CustomPreprocessedDataset(pv_test_df, class_to_idx, best_fn, project_root=PROJECT_ROOT)
    _, _, pv_preds_best, _ = run_variant_inference(model, pv_ds_best, device, batch_size=32)
    pv_acc_best = float(np.mean(pv_preds_best == pv_y_true))

    pv_delta = pv_acc_best - pv_acc_base
    pd_delta = metrics_summary[best_candidate_name]["accuracy"] - metrics_summary["Baseline"]["accuracy"]

    pv_check = {
        "best_variant": best_candidate_name,
        "baseline_acc": round(pv_acc_base, 6),
        "best_variant_acc": round(pv_acc_best, 6),
        "delta_pct": round(pv_delta * 100.0, 3),
        "plantdoc_delta_pct": round(pd_delta * 100.0, 2),
        "conclusion": "No in-domain regression" if pv_delta >= -0.002 else "Minor regression detected",
    }
    print(f"PlantVillage Baseline Acc: {pv_acc_base*100:.3f}% | {best_candidate_name} Acc: {pv_acc_best*100:.3f}% (Delta: {pv_delta*100:+.3f}%)", flush=True)

    # 8. Save Metrics Summary JSON
    full_summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_evaluated": str(ckpt_path),
        "device": str(device),
        "plantdoc_cohort_size": total_samples,
        "plantvillage_test_size": len(pv_test_df),
        "metrics_by_variant": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in metrics_summary.items()
        },
        "paired_analysis_vs_baseline": paired_analysis,
        "plantvillage_regression_check": pv_check,
    }
    json_path = OUTPUT_DIR / "metrics_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"Saved complete metrics summary JSON: {json_path}", flush=True)

    # 9. Generate Visual Comparison Artifact (10 Diverse Samples)
    print("Generating visual example comparison sheet...", flush=True)
    # Pick 10 representative samples:
    # 2 landscape correct, 2 landscape incorrect, 2 portrait, 2 crop-gain, 2 crop-loss
    crop_gains = paired_df[(paired_df["correct_baseline"] == False) & (paired_df["correct_centercrop"] == True)]
    crop_losses = paired_df[(paired_df["correct_baseline"] == True) & (paired_df["correct_centercrop"] == False)]
    base_correct = paired_df[paired_df["correct_baseline"] == True]
    base_errors = paired_df[paired_df["correct_baseline"] == False]

    selected_indices = []
    if len(crop_gains) > 0:
        selected_indices.extend(crop_gains.head(2).index.tolist())
    if len(crop_losses) > 0:
        selected_indices.extend(crop_losses.head(2).index.tolist())
    for idx in base_correct.index:
        if idx not in selected_indices and len(selected_indices) < 6:
            selected_indices.append(idx)
    for idx in base_errors.index:
        if idx not in selected_indices and len(selected_indices) < 10:
            selected_indices.append(idx)

    sample_10_df = paired_df.loc[selected_indices].reset_index(drop=True)
    visual_comparison_path = OUTPUT_DIR / "preprocessing_variants_visual_comparison.png"
    generate_visual_ablation_sheet(
        sample_rows=sample_10_df,
        class_names=class_names,
        variant_preds_dict=predictions_by_variant,
        variant_confs_dict=confs_by_variant,
        out_path=visual_comparison_path,
    )
    print(f"Saved visual variants comparison: {visual_comparison_path}", flush=True)

    # 10. Generate Ablation Dashboard Figure
    print("Rendering exp_6a_ablation_dashboard.png...", flush=True)
    dashboard_path = OUTPUT_DIR / "exp_6a_ablation_dashboard.png"
    generate_ablation_dashboard(
        metrics_dict=metrics_summary,
        paired_dict=paired_analysis,
        pv_check=pv_check,
        out_path=dashboard_path,
    )
    print(f"Saved ablation dashboard: {dashboard_path}", flush=True)

    # 11. Generate Confusion Matrix for Baseline & Best Variant
    print("Generating confusion matrix plots...", flush=True)
    for v_name in ["Baseline", best_candidate_name]:
        cm = confusion_matrix(y_true, predictions_by_variant[v_name], labels=list(range(num_classes)))
        fig_cm, ax_cm = plt.subplots(figsize=(12, 10), dpi=130, facecolor="#0e1410")
        ax_cm.set_facecolor("#131d16")
        im = ax_cm.imshow(cm, interpolation="nearest", cmap="viridis")
        ax_cm.set_title(f"Confusion Matrix: {v_name} on PlantDoc (2,554 Images)", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
        fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ax_cm.tick_params(colors="#94a3b8", labelsize=7)
        ax_cm.set_xlabel("Predicted Canonical Class Index", color="#cbd5e1", fontsize=10)
        ax_cm.set_ylabel("True Canonical Class Index", color="#cbd5e1", fontsize=10)
        cm_path = OUTPUT_DIR / f"confusion_matrix_{v_name.lower()}.png"
        plt.savefig(cm_path, bbox_inches="tight", dpi=130)
        plt.close(fig_cm)
        print(f"Saved: {cm_path}", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("EXPERIMENT EXP-6A COMPLETED SUCCESSFULLY", flush=True)
    print(f"Artifacts saved in: {OUTPUT_DIR}", flush=True)
    print("=" * 76, flush=True)

    return full_summary


if __name__ == "__main__":
    run_exp_6a_ablation()
