from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.gradcam import blend_overlay
from src.pipeline import load_model_and_gate

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
CLASS_NAMES = ["Crazing", "Inclusion"]


def upload(size, intensity, name="surface.png"):
    buffer = BytesIO()
    Image.new("RGB", size, (intensity,) * 3).save(buffer, format="PNG")
    return name, buffer.getvalue(), "image/png"


def accepted_prediction():
    return {
        "status": "ACCEPTED",
        "pred_class": "Crazing",
        "confidence": 90.0,
        "probs": np.array([0.9, 0.1]),
        "gray": np.full((224, 224, 3), 40, dtype=np.uint8),
        "heatmap_rgb": np.full((224, 224, 3), 200, dtype=np.uint8),
        "gate_score": 41.13,
        "threshold": 79.29,
        "low_confidence": False,
    }


class AppTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.resources = (object(), object(), SimpleNamespace(threshold=79.29), CLASS_NAMES)
        self.start_patch("src.pipeline.load_model_and_gate", return_value=self.resources)

    def start_patch(self, path, **kwargs):
        patcher = patch(path, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_opacity_reuses_analysis_and_large_preview_preserves_input(self):
        seen_sizes = []
        overlay_levels = []

        def analyze(image, *_):
            seen_sizes.append(image.size)
            return accepted_prediction()

        def blend(gray, heatmap, alpha):
            image = blend_overlay(gray, heatmap, alpha)
            overlay_levels.append(image.getpixel((0, 0)))
            return image

        self.start_patch("src.pipeline.analyze", side_effect=analyze)
        self.start_patch("src.gradcam.blend_overlay", side_effect=blend)
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        filename = "surface<1>.png"
        app.file_uploader[0].set_value(upload((2048, 1024), 20, filename)).run()
        self.assertEqual(seen_sizes, [(2048, 1024)])
        self.assertIn("surface&lt;1&gt;.png", " ".join(block.value for block in app.markdown))
        self.assertEqual(app.session_state["last_inspection"][1].size, (1024, 512))

        for alpha in (0.65, 0.25, 0.4):
            app.slider[0].set_value(alpha).run()
            self.assertFalse(app.exception)
            self.assertIn("90.00 %", " ".join(block.value for block in app.markdown))
        self.assertEqual(seen_sizes, [(2048, 1024)])
        self.assertEqual(overlay_levels, [(104,)*3, (144,)*3, (80,)*3, (104,)*3])

        app.file_uploader[0].set_value(upload((128, 64), 40, filename)).run()
        self.assertEqual(seen_sizes, [(2048, 1024), (128, 64)])
        self.assertFalse(app.exception)

    def test_rejected_corrupt_and_cleared_uploads_do_not_show_a_previous_prediction(self):
        first = upload((80, 80), 100)
        second = upload((80, 80), 105, "rejected.png")
        withheld = {
            "status": "REJECTED", "reason": "Unfamiliar image", "gate_score": 93.71, "threshold": 79.29
        }
        predict = self.start_patch(
            "src.pipeline.analyze", side_effect=[accepted_prediction(), withheld, accepted_prediction()]
        )
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        app.file_uploader[0].set_value(first).run()
        self.assertTrue(app.slider)
        app.file_uploader[0].set_value(second).run()
        self.assertFalse(app.slider)
        self.assertNotIn("90.00 %", " ".join(block.value for block in app.markdown))
        app.file_uploader[0].set_value(("bad.png", b"broken image", "image/png")).run()
        self.assertTrue(app.error)
        self.assertFalse(app.slider)
        self.assertNotIn("last_inspection", app.session_state)
        app.file_uploader[0].clear().run()
        self.assertFalse(app.error)
        self.assertFalse(app.slider)
        app.file_uploader[0].set_value(first).run()
        self.assertTrue(app.slider)
        self.assertFalse(app.exception)
        self.assertEqual(predict.call_count, 3)

    def test_prediction_and_class_scores_remain_visible_without_a_heatmap(self):
        result = accepted_prediction()
        result["heatmap_rgb"] = None
        self.start_patch("src.pipeline.analyze", return_value=result)
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        app.file_uploader[0].set_value(upload((80, 80), 100)).run()
        text = " ".join(block.value for block in app.markdown)
        self.assertIn("Model score", text)
        self.assertIn("Crazing", text)
        self.assertIn("bar-fill", text)
        self.assertFalse(app.slider)
        self.assertEqual(app.info[0].value, "Heatmap unavailable for this prediction.")
        self.assertFalse(app.exception)

    def test_image_dimension_rejections_keep_the_specific_reason(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        for size, reason in [((32, 32), "Image too small"), ((500, 80), "Extreme aspect ratio")]:
            with self.subTest(size=size):
                app.file_uploader[0].set_value(upload(size, 100)).run()
                text = " ".join(block.value for block in app.markdown)
                self.assertIn("Prediction withheld", text)
                self.assertIn(reason, text)
                self.assertFalse(app.slider)
                self.assertFalse(app.exception)

    def test_app_explains_how_to_download_an_unresolved_model_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            (models / "best_model.keras").write_text(
                "version https://git-lfs.github.com/spec/v1\n", encoding="utf-8"
            )
            (models / "class_names.json").touch()
            (models / "gate_params.npz").touch()
            self.start_patch("src.pipeline.load_model_and_gate", side_effect=lambda: load_model_and_gate(models))
            app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertIn("git lfs pull", app.error[0].value)
        self.assertFalse(app.file_uploader)
        self.assertFalse(app.exception)
