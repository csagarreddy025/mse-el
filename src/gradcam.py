"""
Phase 6: Grad-CAM (Gradient-weighted Class Activation Mapping)
-------------------------------------------------------------
Produces a coarse 7x7 heatmap showing which regions of the input image
had the strongest positive influence on MobileNetV2's predicted class,
upsampled and overlaid on the original image using OpenCV's JET colormap.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

if __package__:
    from .preprocess import IMG_SIZE, MODEL_NAME, prepare_image
else:
    from preprocess import IMG_SIZE, MODEL_NAME, prepare_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

BASE_MODEL_NAME = "resnet50" if MODEL_NAME == "ResNet50" else "mobilenetv2_1.00_224"
LAST_CONV_LAYER_NAME = "conv5_block3_out" if MODEL_NAME == "ResNet50" else "out_relu"


class GradCamUnavailable(RuntimeError):
    """The model lacks the layers needed for a Grad-CAM explanation."""


def compute_gradcam_heatmap(model: tf.keras.Model, img_batch: np.ndarray, class_idx: int | None = None):
    """
    Compute a normalized [0, 1] Grad-CAM heatmap for a preprocessed (1, 224, 224, 3) batch.
    Return (heatmap_2d or None, probs_1d, class_idx).
    """
    try:
        base_model = model.get_layer(BASE_MODEL_NAME)
        last_conv = base_model.get_layer(LAST_CONV_LAYER_NAME)
        gap_layer = model.get_layer("global_avg_pool")
        dropout_layer = model.get_layer("head_dropout")
        pred_layer = model.get_layer("predictions")
    except ValueError as exc:
        raise GradCamUnavailable("The model is missing a Grad-CAM layer.") from exc

    conv_model = tf.keras.Model(inputs=base_model.input, outputs=last_conv.output)
    conv_outputs = conv_model(tf.cast(img_batch, tf.float32), training=False)

    # Grad-CAM needs gradients with respect to these activations only.
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(conv_outputs)
        x = gap_layer(conv_outputs)
        x = dropout_layer(x, training=False)
        preds = pred_layer(x)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        class_score = preds[:, class_idx]

    grads = tape.gradient(class_score, conv_outputs)
    probs = preds[0].numpy()
    if grads is None:
        return None, probs, class_idx
    if not bool(tf.reduce_all(tf.math.is_finite(grads))):
        return None, probs, class_idx

    # Global average pooling of gradients across spatial dimensions (H, W)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each feature map channel by its gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Keep only positive influence (ReLU) and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0).numpy()
    max_val = heatmap.max()
    if not np.isfinite(heatmap).all() or max_val <= 0:
        return None, probs, class_idx

    return heatmap / max_val, probs, class_idx


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Resize a normalized heatmap and apply the JET colormap in RGB order."""
    # Resize heatmap to 224x224 and apply JET colormap (BGR -> RGB)
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE, interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
    jet_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)


def blend_overlay(gray: np.ndarray, heatmap_rgb: np.ndarray, alpha: float) -> Image.Image:
    """Blend already prepared layers at the requested opacity."""
    return Image.fromarray(cv2.addWeighted(gray, 1.0 - alpha, heatmap_rgb, alpha, 0))


def gradcam_layer(model: tf.keras.Model, model_inputs: np.ndarray, class_idx: int) -> np.ndarray | None:
    """Produce an optional explanation for an accepted classification."""
    try:
        heatmap, _, _ = compute_gradcam_heatmap(model, model_inputs, class_idx)
        return colorize_heatmap(heatmap) if heatmap is not None else None
    except (GradCamUnavailable, tf.errors.OpError, cv2.error):
        return None


def generate_gradcam(model: tf.keras.Model, pil_image: Image.Image, class_names: list[str], alpha: float = 0.4):
    """Return an optional overlay, the predicted class and the model's scores."""
    gray, model_input = prepare_image(pil_image)
    heatmap, probs, pred_idx = compute_gradcam_heatmap(model, model_input[None, ...])
    overlay = blend_overlay(gray, colorize_heatmap(heatmap), alpha) if heatmap is not None else None
    return overlay, class_names[pred_idx], probs


def test_gradcam_on_test_set(samples_per_class: int = 2):
    """Run Grad-CAM on 2 test images per class and save outputs/gradcam_samples.png."""
    import matplotlib.pyplot as plt

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(MODELS_DIR / "best_model.keras")
    with open(MODELS_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)

    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, samples_per_class * 2, figsize=(12, 3 * n_classes))
    fig.suptitle("Grad-CAM Explainability on Test Set (Original | Heatmap Overlay)", fontsize=14, fontweight="bold")

    for row, cls_name in enumerate(class_names):
        cls_dir = DATA_DIR / "test" / cls_name
        img_paths = sorted(cls_dir.glob("*"))[:samples_per_class]

        for i, img_path in enumerate(img_paths):
            with Image.open(img_path) as pil_img:
                original = pil_img.convert("RGB")
                overlay_pil, pred_cls, probs = generate_gradcam(model, pil_img, class_names, alpha=0.4)
            conf = float(np.max(probs)) * 100.0

            ax_orig = axes[row, i * 2]
            ax_orig.imshow(original)
            ax_orig.set_title(f"True: {cls_name}", fontsize=9)
            ax_orig.axis("off")

            ax_cam = axes[row, i * 2 + 1]
            if overlay_pil is None:
                ax_cam.text(0.5, 0.5, "Heatmap unavailable", ha="center", va="center")
            else:
                ax_cam.imshow(overlay_pil)
            color = "green" if pred_cls == cls_name else "red"
            ax_cam.set_title(f"Pred: {pred_cls} ({conf:.1f}%)", fontsize=9, color=color)
            ax_cam.axis("off")

            print(f"[{cls_name}] {img_path.name} -> Pred: {pred_cls} ({conf:.2f}%)")

    plt.tight_layout()
    save_path = OUTPUTS_DIR / "gradcam_samples.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Grad-CAM sample grid to: {save_path}")


if __name__ == "__main__":
    test_gradcam_on_test_set(samples_per_class=2)
