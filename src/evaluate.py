"""
Phase 5: Model Evaluation on Held-Out Test Set
----------------------------------------------
Evaluates the saved model on data/test/ (never seen during training),
prints accuracy and per-class precision/recall/F1, and saves:
  - outputs/confusion_matrix.png
  - outputs/training_curves.png
  - outputs/misclassified_samples.png (if any misclassifications occur)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.applications import mobilenet_v2

from preprocess import create_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def plot_training_curves(history_path: Path, save_path: Path):
    """Plot training vs validation accuracy and loss across Stage 1 and Stage 2."""
    with open(history_path, "r") as f:
        hist = json.load(f)

    epochs = range(1, len(hist["accuracy"]) + 1)
    stage1_end = hist["stage1_epochs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(epochs, hist["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    ax1.plot(epochs, hist["val_accuracy"], label="Val Accuracy", marker="o", markersize=3)
    ax1.axvline(x=stage1_end, color="gray", linestyle="--", label="Start Fine-Tuning")
    ax1.set_title("Training vs. Validation Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss
    ax2.plot(epochs, hist["loss"], label="Train Loss", marker="o", markersize=3)
    ax2.plot(epochs, hist["val_loss"], label="Val Loss", marker="o", markersize=3)
    ax2.axvline(x=stage1_end, color="gray", linestyle="--", label="Start Fine-Tuning")
    ax2.set_title("Training vs. Validation Loss", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path: Path):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set)", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to: {save_path}")


def evaluate():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "best_model.keras"
    class_path = MODELS_DIR / "class_names.json"
    history_path = OUTPUTS_DIR / "training_history.json"

    model = tf.keras.models.load_model(model_path)
    with open(class_path, "r") as f:
        class_names = json.load(f)

    _, _, test_ds, _ = create_datasets(preprocess_fn=mobilenet_v2.preprocess_input)

    y_true = []
    y_probs = []
    all_images = []

    for x_batch, y_batch in test_ds:
        preds = model.predict(x_batch, verbose=0)
        y_probs.append(preds)
        y_true.extend(np.argmax(y_batch.numpy(), axis=1))
        all_images.append(x_batch.numpy())

    y_probs = np.vstack(y_probs)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = np.array(y_true)
    all_images = np.vstack(all_images)

    test_acc = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 60)
    print(f"TEST SET EVALUATION ({len(y_true)} images)")
    print("=" * 60)
    print(f"Overall Test Accuracy: {test_acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    plot_confusion_matrix(y_true, y_pred, class_names, OUTPUTS_DIR / "confusion_matrix.png")

    if history_path.exists():
        plot_training_curves(history_path, OUTPUTS_DIR / "training_curves.png")

    # Check for misclassified examples
    mis_idx = np.where(y_true != y_pred)[0]
    print(f"Misclassified test images: {len(mis_idx)} / {len(y_true)}")
    if len(mis_idx) > 0:
        n_show = min(len(mis_idx), 9)
        cols = min(3, n_show)
        rows = (n_show + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.atleast_1d(axes).flatten()

        for i in range(n_show):
            idx = mis_idx[i]
            # Undo MobileNetV2 [-1, 1] scaling back to [0, 1] for display
            img_disp = np.clip((all_images[idx] + 1.0) / 2.0, 0, 1)
            true_lbl = class_names[y_true[idx]]
            pred_lbl = class_names[y_pred[idx]]
            conf = y_probs[idx][y_pred[idx]] * 100
            axes[i].imshow(img_disp)
            axes[i].set_title(f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)", fontsize=9)
            axes[i].axis("off")

        for j in range(n_show, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        mis_path = OUTPUTS_DIR / "misclassified_samples.png"
        plt.savefig(mis_path, dpi=150)
        plt.close(fig)
        print(f"Saved misclassified samples to: {mis_path}")


if __name__ == "__main__":
    evaluate()
