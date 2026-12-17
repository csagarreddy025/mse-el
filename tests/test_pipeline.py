import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.gate import FeatureGate
from src.pipeline import ModelAssetsError, load_model_and_gate, score_batch
from src.preprocess import prepare_image


class PipelineTests(unittest.TestCase):
    def test_preparation_preserves_pixels_and_uses_resnet_scaling(self):
        image = Image.new("RGB", (80, 64), (120, 120, 120))
        display, model_input = prepare_image(image)
        self.assertEqual(display.shape, (224, 224, 3))
        self.assertEqual(model_input.shape, display.shape)
        self.assertEqual(display.dtype, np.uint8)
        self.assertEqual(model_input.dtype, np.float32)
        np.testing.assert_array_equal(display, 120)
        np.testing.assert_allclose(model_input[0, 0], [16.061, 3.221, -3.68], atol=1e-5)
        np.testing.assert_array_equal(prepare_image(image.convert("L"))[1], model_input)

    def test_scoring_preserves_values_and_includes_threshold_ties(self):
        gate = FeatureGate(np.array([[0.0]]), np.eye(1), 2.0)
        inputs = np.zeros((3, 224, 224, 3), dtype=np.float32)
        extractor = Mock(return_value=(np.array([[1.0], [2.0], [2.001]]), np.ones((3, 1))))
        probs, distances, accepted = score_batch(extractor, gate, inputs)
        extractor.assert_called_once_with(inputs, training=False)
        np.testing.assert_array_equal(probs, np.ones((3, 1)))
        np.testing.assert_allclose(distances, [1.0, 2.0, 2.001])
        np.testing.assert_array_equal(accepted, [True, True, False])

    def test_missing_file_and_lfs_pointer_have_distinct_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ModelAssetsError, "Missing model asset best_model"):
                load_model_and_gate(root)
            (root / "class_names.json").write_text('["A"]', encoding="utf-8")
            (root / "gate_params.npz").touch()
            (root / "best_model.keras").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ModelAssetsError, "git lfs pull"):
                load_model_and_gate(root)

    def test_loader_rejects_a_gate_for_a_different_feature_space(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "class_names.json").write_text('["A"]', encoding="utf-8")
            (root / "best_model.keras").touch()
            FeatureGate(np.zeros((1, 2)), np.eye(2), 1).save(root / "gate_params.npz")
            with (
                patch("src.pipeline.tf.keras.models.load_model") as load,
                patch("src.pipeline.build_feature_extractor") as build,
            ):
                build.return_value.output_shape = [(None, 3), (None, 1)]
                with self.assertRaisesRegex(ModelAssetsError, "feature dimensions"):
                    load_model_and_gate(root)
                load.assert_called_once_with(root / "best_model.keras", compile=False)
