import hashlib
import os
import sys
import glob
import torch
import pandas as pd
from collections import Counter

def main():
    print("=== 1. CHECKPOINT SHA-256 VERIFICATION ===")
    ckpt_path = os.path.normpath("ml/experiments/checkpoints/exp_a_agrivision_cnn/best_model.pth")
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    sha = h.hexdigest()
    expected_sha = "fb90487085bb1cf3b3079bd215ca8f0a2672b3cd68623b324e6ab991906336f7"
    print(f"Path: {ckpt_path}")
    print(f"Calculated SHA-256: {sha}")
    print(f"Expected SHA-256:   {expected_sha}")
    match = (sha == expected_sha)
    print(f"SHA MATCH: {match}")
    if not match:
        print("ERROR: Checkpoint SHA-256 mismatch! STOPPING.")
        return 1

    print("\n=== 2. CHECKPOINT METADATA & ARCHITECTURE ===")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"Epoch: {ckpt.get('epoch')}")
    print(f"Top-level ckpt keys: {list(ckpt.keys())}")
    for k in list(ckpt.keys()):
        if k != 'model_state_dict' and k != 'optimizer_state_dict':
            print(f"  {k}: {ckpt[k]}")
    state_dict = ckpt.get("model_state_dict", ckpt)
    print(f"State dict keys: {len(state_dict)}")
    classifier_keys = [k for k in state_dict.keys() if "classif" in k or "fc" in k or "head" in k]
    print(f"Classifier keys: {classifier_keys}")
    if classifier_keys:
        last_cls = classifier_keys[-1]
        print(f"Last classifier layer {last_cls} shape: {state_dict[last_cls].shape}")

    print("\n=== 3. MANIFEST & SPLIT VERIFICATION ===")
    candidates = [
        "ml/data/metadata/split_manifest.csv",
        "ml/data/processed/split_manifest.csv",
        "ml/data/split_manifest.csv"
    ]
    manifest_path = None
    for c in candidates:
        if os.path.exists(c):
            manifest_path = os.path.normpath(c)
            break
    if not manifest_path:
        print(f"ERROR: split_manifest.csv not found in {candidates}!")
        return 1
    print(f"Found manifest at: {manifest_path}")
    df = pd.read_csv(manifest_path)
    print(f"Total manifest rows: {len(df)}")
    print(f"Manifest columns: {list(df.columns)}")
    print(f"First row: {df.iloc[0].to_dict()}")
    dataset_col = "dataset_source"
    split_col = "assigned_split"
    print(f"Using dataset column: {dataset_col}, split column: {split_col}")
    print("Dataset distribution in manifest:")
    print(df[dataset_col].value_counts().to_string())
    print("\nSplit distribution in manifest:")
    print(df.groupby([dataset_col, split_col]).size().to_string())

    print("\n=== 4. DUPLICATE IMAGE LEAKAGE CHECK ===")
    dup_paths = df["image_path"].duplicated().sum()
    print(f"Exact duplicate image_path count in manifest: {dup_paths}")
    df["basename"] = df["image_path"].apply(lambda p: os.path.basename(str(p)))
    base_split_counts = df.groupby("basename")[split_col].nunique()
    leaked_basenames = base_split_counts[base_split_counts > 1]
    print(f"Basenames appearing in multiple splits: {len(leaked_basenames)}")
    if len(leaked_basenames) > 0:
        print("Sample cross-split duplicates:")
        for b in leaked_basenames.index[:10]:
            splits = df[df["basename"] == b][split_col].tolist()
            dsets = df[df["basename"] == b][dataset_col].tolist()
            print(f"  {b}: splits={splits}, datasets={dsets}")

    print("\n=== 5. INVESTIGATE 18-IMAGE PLANTDOC DISCREPANCY ===")
    plantdoc_dir = os.path.normpath("ml/data/raw/plantdoc/PlantDoc-Dataset")
    on_disk_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        on_disk_files.extend(glob.glob(os.path.join(plantdoc_dir, "**", ext), recursive=True))
    print(f"Total image files on disk in PlantDoc-Dataset: {len(on_disk_files)}")
    
    # Manifest paths for plantdoc
    manifest_pd = df[df[dataset_col] == "plantdoc"]
    print(f"PlantDoc rows in manifest: {len(manifest_pd)}")
    
    # Normalize paths
    norm_disk = set(os.path.normpath(p).lower() for p in on_disk_files)
    norm_manifest = set(os.path.normpath(p).lower() for p in manifest_pd["image_path"])
    
    disk_only = norm_disk - norm_manifest
    manifest_only = norm_manifest - norm_disk
    print(f"Images on disk but NOT in manifest: {len(disk_only)}")
    print(f"Images in manifest but NOT on disk: {len(manifest_only)}")
    
    if disk_only:
        print("\nBreakdown of images on disk but missing from manifest:")
        disk_only_by_folder = Counter()
        for p in disk_only:
            folder = os.path.basename(os.path.dirname(p))
            disk_only_by_folder[folder] += 1
            print(f"  [Disk-only]: {p}")
        print("\nDisk-only images by class folder:")
        for folder, cnt in disk_only_by_folder.items():
            print(f"  {folder}: {cnt}")

    print("\n=== 6. INSPECT PREPROCESSING & MODEL SERVICE CONFIG ===")
    sys.path.insert(0, os.getcwd())
    from ml.src.models.model_factory import resolve_verified_classes, load_model_config
    cfg = load_model_config()
    classes = resolve_verified_classes(cfg)
    print(f"Total canonical classes: {len(classes)}")
    print(f"First 3 classes: {classes[:3]}")
    print(f"Last 3 classes: {classes[-3:]}")

    # Verify PlantDoc test set
    pd_test_images = []
    test_dir = os.path.normpath("ml/data/raw/plantdoc/PlantDoc-Dataset/test")
    for root, dirs, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                pd_test_images.append(os.path.join(root, f))
    print(f"\nTotal PlantDoc test images on disk: {len(pd_test_images)}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
