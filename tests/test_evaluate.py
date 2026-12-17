import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.evaluate import SampleResult, evaluate_split, summarize
from src.gate import FeatureGate


class EvaluationTests(unittest.TestCase):
    def test_uses_model_label_order_and_counts_withheld_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Z").mkdir()
            (root / "A").mkdir()
            Image.new("L", (80, 80), 120).save(root / "Z" / "01.png")
            Image.new("L", (80, 80), 80).save(root / "A" / "02.png")
            Image.new("L", (32, 32), 100).save(root / "A" / "03-small.png")
            model = Mock(return_value=(np.array([[0.0], [3.0]]), np.array([[0.4, 0.6], [0.2, 0.8]])))
            gate = FeatureGate(np.array([[0.0], [0.0]]), np.eye(1), 1.0)
            results = evaluate_split(root, model, gate, ["Z", "A"])
        self.assertEqual(model.call_count, 1)
        batch = model.call_args.args[0]
        np.testing.assert_allclose(batch[:, 0, 0, 0], [16.061, -23.939], atol=1e-5)
        report = summarize(results, ["Z", "A"])
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["scored"], 2)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["raw_accuracy"], 0.5)
        self.assertEqual(report["coverage"], 1/3)
        self.assertEqual(report["accuracy_among_accepted"], 0)
        self.assertEqual(report["distance_rejections"], 1)
        self.assertEqual(report["per_class"]["A"]["withheld"], 2)
        self.assertEqual({item["path"] for item in report["rejected"]}, {"A/02.png", "A/03-small.png"})

    def test_when_nothing_passes_accuracy_among_accepted_is_unavailable(self):
        report = summarize([SampleResult("Z/01.png", 0, 0, 0.99, 3.0, "unfamiliar")], ["Z", "A"])
        self.assertEqual(report["coverage"], 0)
        self.assertEqual(report["raw_accuracy"], 1)
        self.assertIsNone(report["accuracy_among_accepted"])

    def test_missing_and_unreadable_test_images_raise_clear_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No test images"):
                evaluate_split(root, None, None, ["Z"])
            (root / "Z").mkdir()
            (root / "Z" / "broken.png").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Cannot read test image Z/broken.png"):
                evaluate_split(root, None, None, ["Z"])
