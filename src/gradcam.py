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
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

try:
    from src.preprocess import MODEL_NAME, get_preprocess_fn, to_grayscale_3ch
except ImportError:
    from preprocess import MODEL_NAME, get_preprocess_fn, to_grayscale_3ch

preprocess_input = get_preprocess_fn(MODEL_NAME)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

IMG_SIZE = (224, 224)
BASE_MODEL_NAME = "resnet50" if MODEL_NAME == "ResNet50" else "mobilenetv2_1.00_224"
LAST_CONV_LAYER_NAME = "conv5_block3_out" if MODEL_NAME == "ResNet50" else "out_relu"


def compute_gradcam_heatmap(model: tf.keras.Model, img_batch: np.ndarray, class_idx: int | None = None):
    """
    Compute a normalized [0, 1] Grad-CAM heatmap for a preprocessed (1, 224, 224, 3) batch.
    Returns: (heatmap_2d, probs_1d, pred_idx)
    """
    base_model = model.get_layer(BASE_MODEL_NAME)
    conv_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer(LAST_CONV_LAYER_NAME).output,
    )
    gap_layer = model.get_layer("global_avg_pool")
    dropout_layer = model.get_layer("head_dropout")
    pred_layer = model.get_layer("predictions")

    img_tensor = tf.cast(img_batch, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(img_tensor, training=False)
        tape.watch(conv_outputs)
        x = gap_layer(conv_outputs)
        x = dropout_layer(x, training=False)
        preds = pred_layer(x)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        class_score = preds[:, class_idx]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM failed: gradients are None.")
    if float(tf.reduce_max(tf.abs(grads))) == 0.0:
        raise RuntimeError("Grad-CAM warning: gradients are all zeros.")

    # Global average pooling of gradients across spatial dimensions (H, W)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each feature map channel by its gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Keep only positive influence (ReLU) and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy(), preds[0].numpy(), class_idx


def generate_gradcam(model: tf.keras.Model, pil_image: Image.Image, class_names: list[str], alpha: float = 0.4):
    """
    Reusable Grad-CAM helper for inference & Streamlit UI.
    Uses the shared `to_grayscale_3ch` preprocessing and draws the JET
    heatmap overlay on the grayscale image.
    Returns: (heatmap_overlay_pil_image, predicted_class, probabilities_array)
    """
    gray_3ch = to_grayscale_3ch(pil_image)  # (224, 224, 3) float32 in [0, 255]
    img_batch = preprocess_input(np.expand_dims(gray_3ch.copy(), axis=0))

    heatmap, probs, pred_idx = compute_gradcam_heatmap(model, img_batch)

    # Resize heatmap to 224x224 and apply JET colormap (BGR -> RGB)
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE, interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
    jet_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    gray_uint8 = np.clip(gray_3ch, 0, 255).astype(np.uint8)
    overlay = cv2.addWeighted(gray_uint8, 1.0 - alpha, jet_rgb, alpha, 0)
    overlay_pil = Image.fromarray(overlay)

    return overlay_pil, class_names[pred_idx], probs


def test_gradcam_on_test_set(samples_per_class: int = 2):
    """Run Grad-CAM on 2 test images per class and save outputs/gradcam_samples.png."""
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
            pil_img = Image.open(img_path)
            overlay_pil, pred_cls, probs = generate_gradcam(model, pil_img, class_names, alpha=0.4)
            conf = float(np.max(probs)) * 100.0

            ax_orig = axes[row, i * 2]
            ax_orig.imshow(pil_img.convert("RGB"))
            ax_orig.set_title(f"True: {cls_name}", fontsize=9)
            ax_orig.axis("off")

            ax_cam = axes[row, i * 2 + 1]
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
