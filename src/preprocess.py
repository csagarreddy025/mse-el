"""
Phase 9: Shared Grayscale Preprocessing & Data Augmentation Pipeline
-------------------------------------------------------------------
Prepares PIL images for inference and TensorFlow datasets for training.
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers
from tensorflow.keras.applications import mobilenet_v2, resnet, resnet_v2

MODEL_NAME = "ResNet50"


def get_preprocess_fn(model_name: str = MODEL_NAME):
    """Return the exact Keras preprocess_input function for the configured backbone."""
    mapping = {
        "ResNet50": resnet.preprocess_input,
        "ResNet50V2": resnet_v2.preprocess_input,
        "MobileNetV2": mobilenet_v2.preprocess_input,
    }
    if model_name not in mapping:
        raise ValueError(f"Unsupported MODEL_NAME: {model_name}")
    return mapping[model_name]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def to_grayscale_3ch(pil_image: Image.Image) -> np.ndarray:
    """
    Convert any PIL image (RGB, RGBA, palette, or already grayscale) to:
      1. Mode 'L' (luminance grayscale), dropping alpha if present
      2. Resized to 224x224
      3. Replicated to 3 channels (224, 224, 3) float32 in [0, 255]
    """
    if pil_image.mode in ("RGBA", "LA", "P"):
        pil_image = pil_image.convert("RGB")
    gray = pil_image.convert("L")
    gray_resized = gray.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(gray_resized, dtype=np.float32)
    return np.stack([arr, arr, arr], axis=-1)


def prepare_image(pil_image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return unscaled uint8 display pixels and the float32 model input."""
    gray = to_grayscale_3ch(pil_image)
    display = gray.astype(np.uint8)
    return display, get_preprocess_fn()(gray)


def get_augmentation_layer():
    """
    Training-only augmentation compatible with [0, 255] 3-channel grayscale images:
    - RandomFlip (horizontal & vertical)
    - RandomRotation (+/- ~54 deg)
    - RandomZoom (+/- 10%)
    - RandomBrightness (+/- 10% in [0, 255])
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            layers.RandomRotation(0.15, seed=SEED),
            layers.RandomZoom(0.1, seed=SEED),
            layers.RandomBrightness(0.1, value_range=(0, 255), seed=SEED),
        ],
        name="data_augmentation",
    )


def _batch_to_grayscale_3ch(images: tf.Tensor) -> tf.Tensor:
    """Convert a batch of [0, 255] RGB images to 3-channel grayscale."""
    gray = tf.image.rgb_to_grayscale(images)
    return tf.image.grayscale_to_rgb(gray)


def create_datasets(
    data_dir: Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    preprocess_fn=None,
):
    """
    Build train, val, and test tf.data.Dataset objects using grayscale 3-channel
    images and an optional model-specific `preprocess_fn` (e.g. mobilenet_v2.preprocess_input).
    Returns: (train_ds, val_ds, test_ds, class_names)
    """
    if preprocess_fn is None:
        preprocess_fn = lambda x: x

    train_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir / "test",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_raw.class_names
    augmentation = get_augmentation_layer()

    train_ds = train_raw.map(
        lambda x, y: (preprocess_fn(augmentation(_batch_to_grayscale_3ch(x), training=True)), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = val_raw.map(
        lambda x, y: (preprocess_fn(_batch_to_grayscale_3ch(x)), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    test_ds = test_raw.map(
        lambda x, y: (preprocess_fn(_batch_to_grayscale_3ch(x)), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def test_grayscale_equivalence():
    """Prove that a color image and its grayscale version give the exact same tensor."""
    rng = np.random.default_rng(42)
    color_arr = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    color_pil = Image.fromarray(color_arr, mode="RGB")
    gray_pil = color_pil.convert("L")

    t_color = to_grayscale_3ch(color_pil)
    t_gray = to_grayscale_3ch(gray_pil)

    assert t_color.shape == (224, 224, 3), f"Unexpected shape: {t_color.shape}"
    assert np.array_equal(t_color, t_gray), "Color and grayscale tensors do not match!"
    print("PASS: Color image and its grayscale version produce the exact same (224, 224, 3) tensor.")


def save_grayscale_augmentation_grid(
    data_dir: Path = DATA_DIR,
    save_path: Path = OUTPUTS_DIR / "grayscale_augmentation_samples.png",
):
    """Save a grid showing: Original | Grayscale (224x224) | Augmented."""
    import matplotlib.pyplot as plt

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=IMG_SIZE,
        batch_size=4,
        label_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    class_names = raw_ds.class_names
    augmentation = get_augmentation_layer()

    images, labels = next(iter(raw_ds))
    gray_images = _batch_to_grayscale_3ch(images)
    aug_images = augmentation(gray_images, training=True)

    fig, axes = plt.subplots(4, 3, figsize=(9, 12))
    fig.suptitle("Original | Grayscale (224x224) | Augmented", fontsize=13, fontweight="bold")

    for row in range(4):
        cls_name = class_names[np.argmax(labels[row])]

        axes[row, 0].imshow(images[row].numpy().astype("uint8"))
        axes[row, 0].set_title(f"Original: {cls_name}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gray_images[row].numpy().astype("uint8"))
        axes[row, 1].set_title("Grayscale 3-ch", fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(np.clip(aug_images[row].numpy(), 0, 255).astype("uint8"))
        axes[row, 2].set_title("Augmented", fontsize=9)
        axes[row, 2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved grayscale augmentation grid to: {save_path}")


if __name__ == "__main__":
    test_grayscale_equivalence()
    save_grayscale_augmentation_grid()
