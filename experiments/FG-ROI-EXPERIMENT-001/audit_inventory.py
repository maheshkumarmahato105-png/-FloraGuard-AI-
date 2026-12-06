import os
import glob
import pandas as pd

def main():
    plantdoc_dir = os.path.normpath("ml/data/raw/plantdoc/PlantDoc-Dataset")
    disk_files = []
    for root, dirs, files in os.walk(plantdoc_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                disk_files.append(os.path.normpath(os.path.join(root, f)))

    print(f"Total image files on disk in PlantDoc-Dataset: {len(disk_files)}")

    # Check subfolders: train vs test on disk
    train_disk = [p for p in disk_files if os.path.normpath("PlantDoc-Dataset\\train").lower() in p.lower()]
    test_disk = [p for p in disk_files if os.path.normpath("PlantDoc-Dataset\\test").lower() in p.lower()]
    other_disk = [p for p in disk_files if p not in train_disk and p not in test_disk]
    print(f"  train/ on disk: {len(train_disk)}")
    print(f"  test/ on disk:  {len(test_disk)}")
    print(f"  other on disk:  {len(other_disk)}")

    manifest = pd.read_csv("ml/data/metadata/split_manifest.csv")
    pd_manifest = manifest[manifest["dataset_source"] == "plantdoc"]
    print(f"\nTotal PlantDoc rows in manifest: {len(pd_manifest)}")
    print("Manifest assigned_split breakdown:")
    print(pd_manifest["assigned_split"].value_counts().to_string())

    disk_set = set(os.path.abspath(p).lower() for p in disk_files)
    manifest_set = set(os.path.abspath(p).lower() for p in pd_manifest["image_path"])

    disk_not_manifest = disk_set - manifest_set
    manifest_not_disk = manifest_set - disk_set

    print(f"\nFiles on disk but NOT in manifest: {len(disk_not_manifest)}")
    for p in sorted(list(disk_not_manifest))[:20]:
        print(f"  Disk only: {p}")

    print(f"Rows in manifest but NOT on disk: {len(manifest_not_disk)}")
    for p in sorted(list(manifest_not_disk))[:20]:
        print(f"  Manifest only: {p}")

    # Inspect all quarantined rows in manifest
    quarantined_df = pd_manifest[pd_manifest["assigned_split"] != "external_plantdoc"]
    print(f"\nTotal non-external_plantdoc rows in manifest: {len(quarantined_df)}")
    for _, r in quarantined_df.iterrows():
        p = r["image_path"]
        exists = os.path.exists(p)
        print(f"  [{r['assigned_split']}] {r['image_filename']} | exists={exists} | format={r['image_format']} | status={r['validation_status']} | path={p}")

    # Also check if any non-image files exist on disk
    all_disk_entries = []
    for root, dirs, files in os.walk(plantdoc_dir):
        for f in files:
            all_disk_entries.append(os.path.normpath(os.path.join(root, f)))
    print(f"\nTotal all files on disk (including non-images): {len(all_disk_entries)}")
    non_images = [p for p in all_disk_entries if not p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    print(f"Non-image files on disk: {len(non_images)}")
    for p in non_images:
        print(f"  Non-image file: {p}")

if __name__ == "__main__":
    main()
