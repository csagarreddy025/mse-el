"""Audit shipped data splits or prepare a fresh split from the source images."""

import argparse
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = PROJECT_ROOT / "archive(1)"
DATA_DIR = PROJECT_ROOT / "data"
SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CLASS_NAME_MAP = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted Surface",
    "rolled-in_scale": "Rolled-in Scale",
    "scratches": "Scratches",
}


def pixel_fingerprint(image: Image.Image) -> str:
    """Hash decoded grayscale pixels and the original dimensions."""
    gray = image.convert("L")
    digest = hashlib.sha256(pack(">II", *gray.size))
    digest.update(gray.tobytes())
    return digest.hexdigest()


def image_files(directory: Path):
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def audit_splits(data_dir: Path = DATA_DIR):
    """Collect identical images by split without changing any files."""
    counts = {}
    groups = defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        filenames = image_files(data_dir / split)
        if not filenames:
            raise ValueError(f"No images found in {data_dir / split}")
        counts[split] = len(filenames)
        for path in filenames:
            with Image.open(path) as image:
                groups[pixel_fingerprint(image)][split].append(path.relative_to(data_dir))

    cross_split = []
    within_split = []
    for group in groups.values():
        if len(group) > 1:
            cross_split.append([path for members in group.values() for path in members])
        within_split.extend(members for members in group.values() if len(members) > 1)
    return counts, len(groups), cross_split, within_split


def inspect_dataset(archive_dir: Path):
    """Inspect source images and retain labels, dimensions and content hashes."""
    print("Source dataset inspection")
    image_paths = image_files(archive_dir)
    records, corrupt_files, mismatches = [], [], []
    sizes, modes, groups = Counter(), Counter(), defaultdict(list)

    for path in image_paths:
        parent = path.parent.name.lower()
        label = CLASS_NAME_MAP.get(parent, parent)
        if parent not in path.stem.lower():
            mismatches.append(path)
        try:
            with Image.open(path) as image:
                digest = pixel_fingerprint(image)
                sizes[image.size] += 1
                modes[image.mode] += 1
        except (OSError, Image.DecompressionBombError) as exc:
            corrupt_files.append((path, str(exc)))
            continue
        groups[digest].append(path)
        records.append({"path": path, "label": label, "hash": digest})

    print(f"Images: {len(image_paths)}. XML files: {sum(1 for _ in archive_dir.rglob('*.xml'))}.")
    print(f"Labels: {dict(Counter(record['label'] for record in records))}")
    print(f"Dimensions: {dict(sizes)}. Modes: {dict(modes)}.")
    print(f"Identical grayscale groups: {sum(len(paths) > 1 for paths in groups.values())}.")
    print(f"Filename/folder mismatches (informational): {len(mismatches)}.")
    print(f"Corrupt images skipped: {len(corrupt_files)}.")
    for path, error in corrupt_files[:5]:
        print(f"  {path}: {error}")
    return records


def create_stratified_splits(records, data_dir: Path, seed: int = 42):
    """Stratify by class while keeping identical pixels together in a new destination."""
    from sklearn.model_selection import train_test_split

    if data_dir.exists():
        raise FileExistsError(f"Choose a new output directory. {data_dir} already exists.")

    groups = defaultdict(list)
    for record in sorted(records, key=lambda item: item["path"]):
        groups[record["hash"]].append(record)
    for members in groups.values():
        labels = {item["label"] for item in members}
        if len(labels) > 1:
            paths = ", ".join(str(item["path"]) for item in members)
            raise ValueError(f"Identical pixels have conflicting labels: {paths}")

    keys = list(groups)
    labels = [groups[key][0]["label"] for key in keys]
    train, other, _, other_labels = train_test_split(keys, labels, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(other, test_size=0.50, stratify=other_labels, random_state=seed)
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError("Identical images were assigned to different splits.")

    destinations = {}
    for split, keys in zip(SPLITS, (train, val, test)):
        for key in keys:
            for record in groups[key]:
                relative = Path(split, record["label"], record["path"].name)
                target_key = relative.as_posix().casefold()
                if target_key in destinations:
                    raise ValueError(f"Multiple source files would write to {relative}")
                destinations[target_key] = (relative, record["path"])

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir.parent) as directory:
        staging = Path(directory) / "split"
        for relative, source in destinations.values():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if data_dir.exists():
            raise FileExistsError(f"Choose a new output directory. {data_dir} already exists.")
        staging.rename(data_dir)

    print("Image counts by split (grouped by exact grayscale content)")
    for split in SPLITS:
        counts = Counter(
            relative.parts[1] for relative, _ in destinations.values() if relative.parts[0] == split
        )
        print(f"  {split}: {sum(counts.values())} images {dict(counts)}")
    print(f"Wrote new splits to {data_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_DIR, help="Directory of source images.")
    parser.add_argument("--output-dir", type=Path, help="New directory for reconstructed data splits.")
    args = parser.parse_args()
    if args.output_dir is None:
        parser.print_help()
    elif not args.archive.is_dir():
        parser.error(f"Source directory does not exist: {args.archive}")
    elif args.output_dir.exists():
        parser.error(f"Choose a new output directory. {args.output_dir} already exists.")
    else:
        try:
            create_stratified_splits(inspect_dataset(args.archive), args.output_dir)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
