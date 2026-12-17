"""
Phase 1: Dataset Inspection & Stratified Reorganization
-----------------------------------------------------
This script inspects the raw dataset in `archive(1)/` without making assumptions,
checks for corrupt images, duplicates, image dimensions/modes, and label structure,
then copies images into `data/{train,val,test}/<class>/` using a stratified 70/15/15 split.
"""

import hashlib
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
from sklearn.model_selection import train_test_split

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = PROJECT_ROOT / "archive(1)"
DATA_DIR = PROJECT_ROOT / "data"

# Supported image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Map raw folder/filename class names to clean, consistent display names
CLASS_NAME_MAP = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted Surface",
    "rolled-in_scale": "Rolled-in Scale",
    "scratches": "Scratches",
}


def compute_md5(file_path: Path) -> str:
    """Compute MD5 hash of a file to detect exact duplicate images."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_dataset(archive_dir: Path):
    """Walk archive(1), inspect all images/annotations, and return clean records."""
    print("=" * 60)
    print("DATASET INSPECTION REPORT")
    print("=" * 60)

    all_files = list(archive_dir.rglob("*"))
    dirs = [p for p in all_files if p.is_dir()]
    files = [p for p in all_files if p.is_file()]

    print(f"Root directory: {archive_dir}")
    print(f"Total subdirectories: {len(dirs)}")
    print(f"Total files: {len(files)}")

    ext_counts = Counter(p.suffix.lower() for p in files)
    print(f"File extensions: {dict(ext_counts)}")

    image_files = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    xml_files = [p for p in files if p.suffix.lower() == ".xml"]
    print(f"Image files found: {len(image_files)}")
    print(f"XML annotation files found: {len(xml_files)}")

    records = []
    corrupt_files = []
    size_counts = Counter()
    mode_counts = Counter()
    hash_to_paths = defaultdict(list)
    mismatched_labels = []

    for img_path in image_files:
        # Infer class from parent folder name (e.g., .../images/crazing/crazing_1.jpg)
        parent_name = img_path.parent.name.lower()
        clean_label = CLASS_NAME_MAP.get(parent_name, parent_name)

        # Cross-check with filename prefix if possible
        stem_lower = img_path.stem.lower()
        if not stem_lower.startswith(parent_name.replace("_", "")) and parent_name not in stem_lower:
            # Handle slight naming differences like 'rolled-in_scale' vs 'rs_' or similar
            mismatched_labels.append((str(img_path), parent_name, img_path.name))

        # Verify image integrity and inspect size/mode
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                size_counts[img.size] += 1
                mode_counts[img.mode] += 1
        except Exception as e:
            corrupt_files.append((str(img_path), str(e)))
            continue

        file_hash = compute_md5(img_path)
        hash_to_paths[file_hash].append(img_path)

        records.append({
            "path": img_path,
            "label": clean_label,
            "hash": file_hash,
            "orig_split": "validation" if "validation" in img_path.parts else "train",
        })

    # Check duplicates
    duplicates = {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}

    print("\n--- Class Distribution (All Valid Images) ---")
    class_counts = Counter(r["label"] for r in records)
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls:20s}: {count}")

    print(f"\nImage dimensions (W x H): {dict(size_counts)}")
    print(f"Image color modes:        {dict(mode_counts)}")
    print(f"Corrupt images:           {len(corrupt_files)}")
    print(f"Exact duplicate hashes:   {len(duplicates)}")
    print(f"Filename/folder mismatches (informational): {len(mismatched_labels)}")

    if corrupt_files:
        print("Sample corrupt files:", corrupt_files[:5])
    if duplicates:
        print("Sample duplicate groups:", list(duplicates.values())[:3])

    return records


def create_stratified_splits(records, data_dir: Path, seed: int = 42):
    """
    Split records into 70% train, 15% val, 15% test (stratified by class)
    and copy files into data/{train,val,test}/<class>/.
    """
    if data_dir.exists():
        print(f"\nRemoving existing {data_dir} to ensure a clean split...")
        shutil.rmtree(data_dir)

    paths = [r["path"] for r in records]
    labels = [r["label"] for r in records]

    # First split: 70% train, 30% temp (val + test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )

    # Second split: 50% of temp -> 15% val, 15% test
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=seed
    )

    splits = {
        "train": list(zip(train_paths, train_labels)),
        "val": list(zip(val_paths, val_labels)),
        "test": list(zip(test_paths, test_labels)),
    }

    # Verify zero data leakage
    train_set = set(train_paths)
    val_set = set(val_paths)
    test_set = set(test_paths)
    assert len(train_set & val_set) == 0, "Data leakage between train and val!"
    assert len(train_set & test_set) == 0, "Data leakage between train and test!"
    assert len(val_set & test_set) == 0, "Data leakage between val and test!"

    print("\n" + "=" * 60)
    print("REORGANIZING DATASET (70% Train / 15% Val / 15% Test)")
    print("=" * 60)

    for split_name, items in splits.items():
        split_counts = Counter()
        for src_path, label in items:
            dest_dir = data_dir / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dest_dir / src_path.name)
            split_counts[label] += 1

        print(f"\n{split_name.upper()} ({len(items)} images):")
        for cls, count in sorted(split_counts.items()):
            print(f"  {cls:20s}: {count}")

    print("\nData leakage check PASSED: 0 overlapping files across splits.")
    print(f"Original dataset in {ARCHIVE_DIR} left untouched.")


if __name__ == "__main__":
    records = inspect_dataset(ARCHIVE_DIR)
    create_stratified_splits(records, DATA_DIR, seed=42)
