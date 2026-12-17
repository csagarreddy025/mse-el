"""
Phase 15: Unified Inference & Rejection Pipeline
----------------------------------------------
Single entry point `analyze()` used by both app.py and evaluation scripts.
"""

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import tensorflow as tf
from PIL import Image

if __package__:
    from .gate import FeatureGate, build_feature_extractor, check_input_validity
    from .gradcam import gradcam_layer
    from .preprocess import prepare_image
else:
    from gate import FeatureGate, build_feature_extractor, check_input_validity
    from gradcam import gradcam_layer
    from preprocess import prepare_image

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LOW_CONFIDENCE_THRESHOLD = 75.0
UNFAMILIAR_IMAGE_REASON = "Does not look like a metal-surface defect image"


class ModelAssetsError(RuntimeError):
    """The local classifier files are missing or incompatible."""


def load_model_and_gate(models_dir: Path = MODELS_DIR):
    """Load the inference-only model, its class order and the matching gate."""
    model_path = models_dir / "best_model.keras"
    class_path = models_dir / "class_names.json"
    gate_path = models_dir / "gate_params.npz"
    for path in (model_path, class_path, gate_path):
        if not path.is_file():
            raise ModelAssetsError(f"Missing model asset {path.name}. Restore it from the repository.")

    try:
        with model_path.open("rb") as file:
            header = file.read(64)
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ModelAssetsError(
                'Download the model with git lfs pull --include="models/best_model.keras".'
            )
        class_names = json.loads(class_path.read_text(encoding="utf-8"))
        if (
            not isinstance(class_names, list)
            or not class_names
            or any(not isinstance(name, str) or not name.strip() for name in class_names)
            or len(set(class_names)) != len(class_names)
        ):
            raise ValueError("class_names.json must contain a list of distinct class names")

        gate = FeatureGate.load(gate_path)
        model = tf.keras.models.load_model(model_path, compile=False)
        feat_model = build_feature_extractor(model)
        embedding_shape, scores_shape = feat_model.output_shape
        feature_count = embedding_shape[-1]
        if scores_shape[-1] != len(class_names):
            raise ValueError("the model output count differs from the class list")
        if gate.means.shape != (len(class_names), feature_count) or gate.precision.shape != (
            feature_count, feature_count
        ):
            raise ValueError("the rejection parameters do not match the model feature dimensions")
        if (
            not np.isfinite(gate.means).all()
            or not np.isfinite(gate.precision).all()
            or not np.isfinite(gate.threshold)
            or gate.threshold < 0
        ):
            raise ValueError("the rejection parameters contain invalid values")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
        raise ModelAssetsError(f"Could not load the model files ({exc}). Restore the matching assets.") from exc

    return model, feat_model, gate, class_names


def score_batch(
    feat_model: tf.keras.Model, gate: FeatureGate, model_inputs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return classifier scores, gate distances and decisions for a prepared batch."""
    embeddings, probs = feat_model(model_inputs, training=False)
    distances = gate.score_embeddings(np.asarray(embeddings))
    return np.asarray(probs), distances, gate.accepts(distances)


def analyze(
    pil_image: Image.Image,
    model: tf.keras.Model,
    feat_model: tf.keras.Model,
    gate: FeatureGate,
    class_names: list[str],
) -> dict:
    """
    Run Layer 1 (validity) -> Layer 2 (Mahalanobis OOD gate) -> Classifier + Grad-CAM.
    If rejected, returns NO class label, NO probabilities, and NO Grad-CAM.
    """
    # Layer 1: Input validity
    valid, reason = check_input_validity(pil_image)
    if not valid:
        return {
            "status": "REJECTED",
            "reason": reason,
            "gate_score": None,
            "threshold": gate.threshold,
        }

    # Layer 2: Feature-space Mahalanobis OOD gate
    gray, model_input = prepare_image(pil_image)
    batch = model_input[None, ...]
    predictions, distances, accepted = score_batch(feat_model, gate, batch)
    dist = float(distances[0])

    if not accepted[0]:
        return {
            "status": "REJECTED",
            "reason": UNFAMILIAR_IMAGE_REASON,
            "gate_score": round(dist, 2),
            "threshold": round(gate.threshold, 2),
        }

    # Accepted -> run classifier + Grad-CAM
    probs = predictions[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx]) * 100.0

    return {
        "status": "ACCEPTED",
        "pred_class": class_names[pred_idx],
        "confidence": confidence,
        "probs": probs,
        "gray": gray,
        "heatmap_rgb": gradcam_layer(model, batch, pred_idx),
        "gate_score": round(dist, 2),
        "threshold": round(gate.threshold, 2),
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
    }
