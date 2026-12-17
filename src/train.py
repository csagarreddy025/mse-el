"""
Phase 4: Two-Stage Training (Feature Extraction + Fine-Tuning)
--------------------------------------------------------------
Stage 1: Train only the classification head with MobileNetV2 frozen.
Stage 2: Unfreeze top MobileNetV2 layers (from layer 100) and fine-tune
         with a much lower learning rate (1e-5).
Saves the best model to models/metal_defect_mobilenetv2.keras and
training history to outputs/training_history.json.
"""

import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from model import build_model, unfreeze_for_finetuning
from preprocess import create_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

STAGE1_EPOCHS = 15
STAGE2_EPOCHS = 15
FINE_TUNE_AT = 100


def get_callbacks(checkpoint_path: Path):
    """Create EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau callbacks."""
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def train():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _, class_names = create_datasets(preprocess_fn=mobilenet_v2.preprocess_input)

    # Save class names order
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    best_model_path = MODELS_DIR / "best_model.keras"

    # --- Stage 1: Frozen Base ---
    print("\n" + "=" * 60)
    print("STAGE 1: Training Classification Head (Base Frozen, lr=1e-3)")
    print("=" * 60)
    model, base_model = build_model(num_classes=len(class_names), dropout_rate=0.3, learning_rate=1e-3)
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=get_callbacks(best_model_path),
    )

    # --- Stage 2: Fine-Tuning ---
    print("\n" + "=" * 60)
    print(f"STAGE 2: Fine-Tuning Top Layers (from layer {FINE_TUNE_AT}, lr=1e-5)")
    print("=" * 60)
    model = unfreeze_for_finetuning(model, base_model, fine_tune_at=FINE_TUNE_AT, learning_rate=1e-5)
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=get_callbacks(best_model_path),
    )

    # Combine histories and save to JSON for Phase 5 plotting
    combined_history = {
        "stage1_epochs": len(history1.history["loss"]),
        "accuracy": [float(v) for v in history1.history["accuracy"] + history2.history["accuracy"]],
        "val_accuracy": [float(v) for v in history1.history["val_accuracy"] + history2.history["val_accuracy"]],
        "loss": [float(v) for v in history1.history["loss"] + history2.history["loss"]],
        "val_loss": [float(v) for v in history1.history["val_loss"] + history2.history["val_loss"]],
    }
    history_path = OUTPUTS_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(combined_history, f, indent=2)

    print(f"\nTraining complete! Best model saved to: {best_model_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    train()
