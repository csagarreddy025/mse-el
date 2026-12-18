import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data_prep import audit_splits, create_stratified_splits, pixel_fingerprint


def write_image(path, intensity):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (24, 24), intensity)
    image.save(path)
    return pixel_fingerprint(image)


class SplitTests(unittest.TestCase):
    def test_audit_detects_renamed_images_and_different_encodings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_image(root / "train/Patches/first.png", 20)
            write_image(root / "val/Patches/renamed.bmp", 20)
            write_image(root / "test/Patches/one.png", 60)
            write_image(root / "test/Patches/two.bmp", 60)
            counts, unique, cross, within = audit_splits(root)
        self.assertEqual(counts, {"train": 1, "val": 1, "test": 2})
        self.assertEqual(unique, 2)
        self.assertEqual([[p.as_posix() for p in files] for files in cross], [
            ["train/Patches/first.png", "val/Patches/renamed.bmp"]
        ])
        self.assertEqual([[p.as_posix() for p in files] for files in within], [
            ["test/Patches/one.png", "test/Patches/two.bmp"]
        ])

    def test_split_preparation_keeps_duplicate_groups_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for label, offset in (("A", 0), ("B", 100)):
                for index in range(15):
                    path = root / "raw" / label / f"{index}.png"
                    records.append({"path": path, "label": label, "hash": write_image(path, index + offset)})
            renamed = root / "raw/A/renamed.bmp"
            records.append({"path": renamed, "label": "A", "hash": write_image(renamed, 0)})
            output = root / "new"
            create_stratified_splits(records, output)
            counts, unique, cross, within = audit_splits(output)
            self.assertEqual(sum(counts.values()), 31)
            self.assertEqual(unique, 30)
            self.assertFalse(cross)
            self.assertEqual({path.name for path in within[0]}, {"0.png", "renamed.bmp"})

    def test_conflicting_labels_fail_and_existing_destination_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for label in ("A", "B"):
                path = root / "raw" / label / "1.png"
                records.append({"path": path, "label": label, "hash": write_image(path, 20)})
            output = root / "new"
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                create_stratified_splits(records, output)
            self.assertFalse(output.exists())
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                create_stratified_splits(records, output)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
