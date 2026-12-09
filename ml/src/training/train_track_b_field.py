"""Track B: Isolated Real-World Field Domain Adaptation for AgriVision-CNN.

Strictly preserves `ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth`
read-only as initialization weights and saves outputs exclusively to:
    ml/experiments/checkpoints/exp_b_field_adapted/best_model.pth

Zero test leakage guarantee:
  - `PlantVillage test` (N=8,123) and `PlantDoc test/` (N=236) are NEVER seen during
    training, validation, early stopping, or temperature calibration.
  - Adapts on `PlantVillage train` (N=37,844) + 85% stratified `PlantDoc train/`
    with strong background/lighting/crop domain randomization, and validates on
    `PlantVillage validation` (N=8,127) + held-out 15% `PlantDoc train-val`.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config_loader import PROJECT_ROOT, load_dataset_config
from evaluation.calibration import (
    compute_ece,
    compute_multiclass_brier_score,
    fit_temperature_scaling,
    softmax_numpy,
)
from models import create_model, load_model_config, resolve_verified_classes, set_reproducible_seed
from preprocess import LetterboxResize, get_eval_transform, safe_load_rgb

EXP_A_CKPT = PROJECT_ROOT / "ml" / "experiments" / "checkpoints" / "exp_a_agrivision_cnn" / "best_model.pth"
EXP_B_DIR = PROJECT_ROOT / "ml" / "experiments" / "checkpoints" / "exp_b_field_adapted"
REPORT_DIR = PROJECT_ROOT / "experiments" / "TRACK_B_FIELD_ADAPTATION"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _resize_to_jpeg_bytes(path: Path, max_side: int = 384) -> bytes:
    img = safe_load_rgb(path)
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class MixedDomainTrainDataset(Dataset):
    """Balanced domain-randomized dataset combining PlantVillage train & PlantDoc train-split."""

    def __init__(
        self,
        pv_items: List[Tuple[Path, int]],
        pd_cached_bytes: List[Tuple[bytes, int]],
        num_classes: int,
        samples_per_epoch: int,
        pd_fraction: float,
        pv_transform,
        pd_transform,
        seed: int = 42,
    ) -> None:
        self.pv_items = pv_items
        self.num_classes = num_classes
        self.samples_per_epoch = samples_per_epoch
        self.pd_fraction = pd_fraction
        self.pv_transform = pv_transform
        self.pd_transform = pd_transform

        self.pv_by_cls: Dict[int, List[Path]] = {c: [] for c in range(num_classes)}
        for p, c in pv_items:
            self.pv_by_cls[c].append(p)
        self.pv_classes = [c for c, lst in self.pv_by_cls.items() if lst]

        self.pd_by_cls: Dict[int, List[bytes]] = {}
        for jb, c in pd_cached_bytes:
            self.pd_by_cls.setdefault(c, []).append(jb)
        self.pd_classes = sorted(self.pd_by_cls.keys())
        pd_counts = np.array([len(self.pd_by_cls[c]) for c in self.pd_classes], dtype=np.float64)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(pd_counts, 1.0))
        self.pd_cls_probs = inv_sqrt / np.sum(inv_sqrt)

        self.epoch_plan: List[Tuple[str, int, int]] = []
        self.resample_epoch(0)

    def resample_epoch(self, epoch: int) -> None:
        r = np.random.default_rng(42 + epoch * 997)
        n_pd = int(round(self.samples_per_epoch * self.pd_fraction))
        n_pv = self.samples_per_epoch - n_pd
        plan: List[Tuple[str, int, int]] = []

        for _ in range(n_pv):
            c = int(r.choice(self.pv_classes))
            lst = self.pv_by_cls[c]
            idx = int(r.integers(0, len(lst)))
            plan.append(("pv", c, idx))

        for _ in range(n_pd):
            c = int(r.choice(self.pd_classes, p=self.pd_cls_probs))
            lst = self.pd_by_cls[c]
            idx = int(r.integers(0, len(lst)))
            plan.append(("pd", c, idx))

        r.shuffle(plan)
        self.epoch_plan = plan

    def __len__(self) -> int:
        return len(self.epoch_plan)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        src, cls_idx, item_idx = self.epoch_plan[idx]
        if src == "pv":
            rgb = safe_load_rgb(self.pv_by_cls[cls_idx][item_idx])
            return self.pv_transform(rgb), cls_idx
        rgb = Image.open(BytesIO(self.pd_by_cls[cls_idx][item_idx])).convert("RGB")
        return self.pd_transform(rgb), cls_idx


class EvalListDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], transform, preload_max_side: int | None = None) -> None:
        self.transform = transform
        self.labels = [c for _, c in items]
        self.preloaded_bytes: List[bytes] | None = None
        self.paths = [p for p, _ in items]
        if preload_max_side is not None:
            def _load(p: Path) -> bytes:
                return _resize_to_jpeg_bytes(p, preload_max_side)
            with ThreadPoolExecutor(max_workers=8) as ex:
                self.preloaded_bytes = list(ex.map(_load, self.paths))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.preloaded_bytes is not None:
            rgb = Image.open(BytesIO(self.preloaded_bytes[idx])).convert("RGB")
        else:
            rgb = safe_load_rgb(self.paths[idx])
        return self.transform(rgb), self.labels[idx]


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Dict:
    model.eval()
    all_logits = []
    all_labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs = softmax_numpy(logits_np, temperature=1.0)
    preds = np.argmax(probs, axis=1)
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top1 = float(accuracy_score(labels_np, preds))
    top3 = float(np.mean([labels_np[i] in top3_idx[i] for i in range(len(labels_np))]))
    present = sorted(set(labels_np.tolist()))
    macro_f1 = float(f1_score(labels_np, preds, labels=present, average="macro", zero_division=0))
    return {
        "n": int(len(labels_np)),
        "top1": top1,
        "top3": top3,
        "macro_f1": macro_f1,
        "logits": logits_np,
        "labels": labels_np,
    }


def main() -> None:
    t0 = time.time()
    set_reproducible_seed(42)
    EXP_B_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    exp_a_hash_before = sha256_file(EXP_A_CKPT)
    print(f"Exp-A SHA-256 (before): {exp_a_hash_before}", flush=True)

    dataset_cfg = load_dataset_config()
    model_cfg = load_model_config()
    class_names, class_mapping = resolve_verified_classes(model_cfg)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)

    norm_mean = dataset_cfg["normalization"]["mean"]
    norm_std = dataset_cfg["normalization"]["std"]
    eval_tf = get_eval_transform(dataset_cfg)

    # Strong domain-randomization transforms preserving disease lesion color cues
    pv_train_tf = transforms.Compose([
        transforms.RandomApply([LetterboxResize((256, 256), True, "constant", (124, 116, 104))], p=0.4),
        transforms.RandomResizedCrop(224, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.04),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
    ])

    pd_train_tf = transforms.Compose([
        transforms.RandomChoice([
            LetterboxResize((224, 224), True, "constant", (124, 116, 104)),
            transforms.RandomResizedCrop(224, scale=(0.50, 1.0), ratio=(0.75, 1.33)),
            transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224)]),
        ]),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=22),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), value="random"),
    ])

    manifest = pd.read_csv(PROJECT_ROOT / "ml" / "data" / "metadata" / "split_manifest.csv", low_memory=False)

    def _pv_items(split_name: str) -> List[Tuple[Path, int]]:
        df = manifest[manifest["assigned_split"] == split_name]
        items = []
        for _, r in df.iterrows():
            rel = str(r.get("processed_path") or r["image_path"])
            items.append((PROJECT_ROOT / rel, class_to_idx[str(r["canonical_class"])]))
        return items

    pv_train_items = _pv_items("train")
    pv_val_items = _pv_items("validation")
    pv_test_items = _pv_items("test")

    pd_all = manifest[manifest["assigned_split"] == "external_plantdoc"].copy()
    pd_train_pool_df = pd_all[~pd_all["image_path"].astype(str).str.contains("/test/")].reset_index(drop=True)
    pd_test_df = pd_all[pd_all["image_path"].astype(str).str.contains("/test/")].reset_index(drop=True)

    # Stratified 85/15 split inside PlantDoc train/ (NEVER touching PlantDoc test/)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    pd_pool_labels = [class_to_idx[str(c)] for c in pd_train_pool_df["canonical_class"]]
    tr_idx, val_idx = next(splitter.split(np.zeros(len(pd_pool_labels)), pd_pool_labels))

    pd_tr_items = [
        (PROJECT_ROOT / str(pd_train_pool_df.iloc[i]["image_path"]), pd_pool_labels[i])
        for i in tr_idx
    ]
    pd_val_items = [
        (PROJECT_ROOT / str(pd_train_pool_df.iloc[i]["image_path"]), pd_pool_labels[i])
        for i in val_idx
    ]
    pd_test_items = [
        (PROJECT_ROOT / str(r["image_path"]), class_to_idx[str(r["canonical_class"])])
        for _, r in pd_test_df.iterrows()
    ]

    print(
        f"Splits -> pv_train={len(pv_train_items)}, pd_train={len(pd_tr_items)}, "
        f"pv_val={len(pv_val_items)}, pd_val={len(pd_val_items)}, "
        f"HELD-OUT pv_test={len(pv_test_items)}, pd_test={len(pd_test_items)}",
        flush=True,
    )

    print("Pre-caching PlantDoc train images (max side 384px JPEG bytes) in RAM...", flush=True)
    def _load_cached(it: Tuple[Path, int]) -> Tuple[bytes, int]:
        return _resize_to_jpeg_bytes(it[0], 384), it[1]
    with ThreadPoolExecutor(max_workers=8) as ex:
        pd_tr_cached = list(ex.map(_load_cached, pd_tr_items))

    train_ds = MixedDomainTrainDataset(
        pv_items=pv_train_items,
        pd_cached_bytes=pd_tr_cached,
        num_classes=num_classes,
        samples_per_epoch=12000,
        pd_fraction=0.45,
        pv_transform=pv_train_tf,
        pd_transform=pd_train_tf,
        seed=42,
    )
    pv_val_ds = EvalListDataset(pv_val_items, eval_tf, preload_max_side=None)
    pd_val_ds = EvalListDataset(pd_val_items, eval_tf, preload_max_side=384)
    pv_test_ds = EvalListDataset(pv_test_items, eval_tf, preload_max_side=None)
    pd_test_ds = EvalListDataset(pd_test_items, eval_tf, preload_max_side=384)

    # Note: Do not set persistent_workers=True on train_loader because resample_epoch mutates epoch_plan each epoch!
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    pv_val_loader = DataLoader(pv_val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    pd_val_loader = DataLoader(pd_val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    pv_test_loader = DataLoader(pv_test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    pd_test_loader = DataLoader(pd_test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    # Load exp_a read-only as initialization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_a_ckpt = torch.load(EXP_A_CKPT, map_location="cpu", weights_only=False)
    model = create_model(
        architecture=exp_a_ckpt["architecture_name"],
        model_config=exp_a_ckpt["model_config"],
        num_classes=num_classes,
    )
    model.load_state_dict(exp_a_ckpt["model_state_dict"], strict=True)
    model.to(device)

    epochs = 16
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_epoch = -1
    best_state = None
    history = []

    print(f"Starting Track B domain adaptation on {device} for {epochs} epochs...", flush=True)
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        train_ds.resample_epoch(ep)
        model.train()
        running_loss = 0.0
        total_tr = 0
        correct_tr = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            correct_tr += int((logits.argmax(dim=1) == y).sum().item())
            total_tr += bs

        scheduler.step()
        pv_val_m = evaluate_loader(model, pv_val_loader, device, num_classes)
        pd_val_m = evaluate_loader(model, pd_val_loader, device, num_classes)

        # Require in-domain PV val >= 96% and weight field macro-F1 strongly
        combo_score = 0.40 * pv_val_m["macro_f1"] + 0.60 * pd_val_m["macro_f1"]
        if pv_val_m["top1"] < 0.96:
            combo_score -= 0.50

        rec = {
            "epoch": ep,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": round(running_loss / total_tr, 4),
            "train_acc": round(correct_tr / total_tr, 4),
            "pv_val_top1": round(pv_val_m["top1"], 4),
            "pv_val_macro_f1": round(pv_val_m["macro_f1"], 4),
            "pd_val_top1": round(pd_val_m["top1"], 4),
            "pd_val_top3": round(pd_val_m["top3"], 4),
            "pd_val_macro_f1": round(pd_val_m["macro_f1"], 4),
            "combo_score": round(combo_score, 4),
            "elapsed_s": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        is_best = combo_score > best_score
        if is_best:
            best_score = combo_score
            best_epoch = ep
            best_state = deepcopy(model.state_dict())

        print(
            f"Ep {ep:02d}/{epochs} | tr_acc={rec['train_acc']:.4f} | "
            f"pv_val={rec['pv_val_top1']:.4f} (F1={rec['pv_val_macro_f1']:.4f}) | "
            f"pd_val={rec['pd_val_top1']:.4f} top3={rec['pd_val_top3']:.4f} (F1={rec['pd_val_macro_f1']:.4f}) | "
            f"score={rec['combo_score']:.4f} {'*BEST*' if is_best else ''} ({rec['elapsed_s']}s)",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)

    # Fit temperature scaling strictly on combined validation logits (pv_val + pd_val), NEVER test!
    pv_val_final = evaluate_loader(model, pv_val_loader, device, num_classes)
    pd_val_final = evaluate_loader(model, pd_val_loader, device, num_classes)
    # Balance validation representation when fitting T so field distribution isn't drowned 23:1 by PV
    rep_factor = max(1, len(pv_val_final["labels"]) // max(1, len(pd_val_final["labels"]) * 2))
    cal_logits = np.concatenate([pv_val_final["logits"], np.repeat(pd_val_final["logits"], rep_factor, axis=0)], axis=0)
    cal_labels = np.concatenate([pv_val_final["labels"], np.repeat(pd_val_final["labels"], rep_factor, axis=0)], axis=0)
    ts_fit = fit_temperature_scaling(cal_logits, cal_labels)
    opt_temp = float(ts_fit["optimal_temperature"])

    # Evaluate on untouched held-out test sets
    pv_test_m = evaluate_loader(model, pv_test_loader, device, num_classes)
    pd_test_m = evaluate_loader(model, pd_test_loader, device, num_classes)

    def _cal_summary(m: Dict, temp: float) -> Dict:
        probs_t1 = softmax_numpy(m["logits"], temperature=1.0)
        probs_cal = softmax_numpy(m["logits"], temperature=temp)
        ece_1, info_1 = compute_ece(m["labels"], probs_t1)
        ece_c, info_c = compute_ece(m["labels"], probs_cal)
        brier_1 = compute_multiclass_brier_score(m["labels"], probs_t1)
        brier_c = compute_multiclass_brier_score(m["labels"], probs_cal)
        max_logits = np.max(m["logits"], axis=1)
        lse = max_logits + np.log(np.sum(np.exp(m["logits"] - max_logits[:, None]), axis=1))
        energies = -lse
        return {
            "n": m["n"],
            "top1_acc": round(m["top1"], 4),
            "top3_acc": round(m["top3"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "ece_T1": round(float(ece_1), 4),
            "ece_T_cal": round(float(ece_c), 4),
            "brier_T1": round(float(brier_1), 4),
            "brier_T_cal": round(float(brier_c), 4),
            "mean_conf_T1": round(float(info_1["mean_confidence"]), 4),
            "mean_conf_T_cal": round(float(info_c["mean_confidence"]), 4),
            "max_logit_p05": round(float(np.percentile(max_logits, 5)), 3),
            "max_logit_p50": round(float(np.percentile(max_logits, 50)), 3),
            "energy_p50": round(float(np.percentile(energies, 50)), 3),
            "energy_p95": round(float(np.percentile(energies, 95)), 3),
        }

    # Save isolated Track B checkpoint
    out_ckpt_path = EXP_B_DIR / "best_model.pth"
    new_ckpt = {
        "schema_version": exp_a_ckpt.get("schema_version", "1.0"),
        "architecture_name": exp_a_ckpt["architecture_name"],
        "model_config": exp_a_ckpt["model_config"],
        "num_classes": num_classes,
        "class_names": class_names,
        "class_mapping": class_mapping,
        "epoch": best_epoch,
        "best_val_macro_f1": round(pv_val_final["macro_f1"], 6),
        "best_pd_val_macro_f1": round(pd_val_final["macro_f1"], 6),
        "calibration_temperature": opt_temp,
        "is_trained": True,
        "is_emergency_checkpoint": False,
        "random_seed": 42,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_checkpoint_sha256": exp_a_hash_before,
        "model_state_dict": best_state,
    }
    torch.save(new_ckpt, out_ckpt_path)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "exp_a_sha256_before": exp_a_hash_before,
        "exp_a_sha256_after": sha256_file(EXP_A_CKPT),
        "exp_b_ckpt_path": str(out_ckpt_path.relative_to(PROJECT_ROOT)),
        "exp_b_sha256": sha256_file(out_ckpt_path),
        "best_epoch": best_epoch,
        "temperature_fit": ts_fit,
        "pv_val": _cal_summary(pv_val_final, opt_temp),
        "pd_val": _cal_summary(pd_val_final, opt_temp),
        "pv_test_heldout": _cal_summary(pv_test_m, opt_temp),
        "pd_test_heldout": _cal_summary(pd_test_m, opt_temp),
        "history": history,
    }
    (REPORT_DIR / "track_b_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== TRACK B FINAL VALIDATION & HELD-OUT TEST SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
