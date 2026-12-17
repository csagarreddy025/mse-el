"""
Phase 15: Unified Inference & Rejection Pipeline
----------------------------------------------
Single entry point `analyze()` used by both app.py and evaluation scripts.
"""

import numpy as np
import tensorflow as tf
from PIL import Image

try:
    from src.gate import FeatureGate, build_feature_extractor, check_input_validity
    from src.gradcam import generate_gradcam
    from src.preprocess import MODEL_NAME, get_preprocess_fn, to_grayscale_3ch
except ImportError:
    from gate import FeatureGate, build_feature_extractor, check_input_validity
    from gradcam import generate_gradcam
    from preprocess import MODEL_NAME, get_preprocess_fn, to_grayscale_3ch

preprocess_input = get_preprocess_fn(MODEL_NAME)

LOW_CONFIDENCE_THRESHOLD = 75.0


def analyze(
    pil_image: Image.Image,
    model: tf.keras.Model,
    feat_model: tf.keras.Model,
    gate: FeatureGate,
    class_names: list[str],
    alpha: float = 0.4,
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
    gray_3ch = to_grayscale_3ch(pil_image)
    batch = preprocess_input(np.expand_dims(gray_3ch.copy(), axis=0))
    emb, _ = feat_model.predict(batch, verbose=0)
    in_domain, dist = gate.is_in_domain(emb[0])

    if not in_domain:
        return {
            "status": "REJECTED",
            "reason": "Does not look like a metal-surface defect image",
            "gate_score": round(dist, 2),
            "threshold": round(gate.threshold, 2),
        }

    # Accepted -> run classifier + Grad-CAM
    overlay_pil, pred_class, probs = generate_gradcam(model, pil_image, class_names, alpha=alpha)
    confidence = float(np.max(probs)) * 100.0

    return {
        "status": "ACCEPTED",
        "pred_class": pred_class,
        "confidence": confidence,
        "probs": probs,
        "overlay": overlay_pil,
        "gate_score": round(dist, 2),
        "threshold": round(gate.threshold, 2),
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
    }
