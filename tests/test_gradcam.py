import unittest
from unittest.mock import Mock, patch

import numpy as np
import tensorflow as tf
from PIL import Image

from src.gate import FeatureGate
from src.gradcam import (
    BASE_MODEL_NAME, LAST_CONV_LAYER_NAME, blend_overlay, compute_gradcam_heatmap, generate_gradcam,
    gradcam_layer,
)
from src.pipeline import analyze


def model_fixture(kernel):
    """Build a tiny model with the same named layers as the shipped model."""
    layers = tf.keras.layers
    image = layers.Input((8, 8, 3))
    features = layers.Conv2D(
        1, 1, kernel_initializer="ones", use_bias=False, name=LAST_CONV_LAYER_NAME
    )(image)
    backbone = tf.keras.Model(image, features, name=BASE_MODEL_NAME)
    image = layers.Input((8, 8, 3))
    pooled = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone(image))
    dropped = layers.Dropout(0.4, name="head_dropout")(pooled)
    scores = layers.Dense(
        2, activation="softmax", use_bias=False, name="predictions",
        kernel_initializer=tf.keras.initializers.Constant([kernel]),
    )(dropped)
    return tf.keras.Model(image, scores)


class GradCamTests(unittest.TestCase):
    def test_gradient_map_available_and_unavailable(self):
        inputs = np.ones((1, 8, 8, 3), dtype=np.float32)
        heatmap, scores, index = compute_gradcam_heatmap(model_fixture([0.4, -0.2]), inputs)
        np.testing.assert_array_equal(heatmap, np.ones((8, 8)))
        self.assertEqual(index, 0)
        self.assertGreater(scores[0], scores[1])
        for kernel in ([0.0, 0.0], [float("nan"), 0.0]):
            with self.subTest(kernel=kernel):
                heatmap, _, _ = compute_gradcam_heatmap(model_fixture(kernel), inputs)
                self.assertIsNone(heatmap)

    def test_accepted_class_survives_missing_heatmap(self):
        image = Image.new("L", (80, 80), 128)
        extractor = Mock(return_value=(np.array([[0.0]]), np.array([[0.3, 0.7]])))
        gate = FeatureGate(np.array([[0.0], [2.0]]), np.eye(1), 1.0)
        model = Mock()
        with patch("src.pipeline.gradcam_layer", return_value=None) as explain:
            result = analyze(image, model, extractor, gate, ["A", "B"])
        self.assertEqual(result["status"], "ACCEPTED")
        self.assertEqual(result["pred_class"], "B")
        self.assertIsNone(result["heatmap_rgb"])
        self.assertTrue(result["low_confidence"])
        np.testing.assert_array_equal(result["probs"], [0.3, 0.7])
        self.assertEqual(explain.call_args.args[2], 1)

    def test_rejection_skips_the_explanation(self):
        image = Image.new("L", (80, 80), 128)
        extractor = Mock(return_value=(np.array([[10.0]]), np.array([[0.3, 0.7]])))
        gate = FeatureGate(np.array([[0.0], [2.0]]), np.eye(1), 1.0)
        with patch("src.pipeline.gradcam_layer") as explain:
            result = analyze(image, Mock(), extractor, gate, ["A", "B"])
        self.assertEqual(result["status"], "REJECTED")
        self.assertNotIn("probs", result)
        self.assertNotIn("pred_class", result)
        explain.assert_not_called()

    def test_optional_explanation_handles_a_missing_layer(self):
        model = Mock()
        model.get_layer.side_effect = ValueError("no Grad-CAM backbone")
        self.assertIsNone(gradcam_layer(model, np.empty((1, 8, 8, 3)), 0))

    def test_opacity_blending_keeps_layer_inputs(self):
        gray = np.full((4, 4, 3), 40, dtype=np.uint8)
        colors = np.full_like(gray, 200)
        np.testing.assert_array_equal(np.asarray(blend_overlay(gray, colors, 0.25)), 80)
        np.testing.assert_array_equal(np.asarray(blend_overlay(gray, colors, 0.75)), 160)
        np.testing.assert_array_equal(gray, 40)
        np.testing.assert_array_equal(colors, 200)

    def test_standalone_helper_can_return_scores_without_a_map(self):
        image = Image.new("L", (80, 80), 128)
        with patch(
            "src.gradcam.compute_gradcam_heatmap", return_value=(None, np.array([0.7, 0.3]), 0)
        ):
            overlay, label, scores = generate_gradcam(Mock(), image, ["A", "B"])
        self.assertIsNone(overlay)
        self.assertEqual(label, "A")
        np.testing.assert_array_equal(scores, [0.7, 0.3])
