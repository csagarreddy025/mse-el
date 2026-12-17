"""
Phase 26: Resumable 105-Epoch ResNet50 Training (Stage 1 + Stage 2)
-----------------------------------------------------------------
- Stage 1: Frozen ResNet50 base, 10 epochs, lr=1e-3
- Stage 2: Unfreeze conv5_block* (BatchNorm frozen), 95 epochs (global 11..105), lr=1e-5
- Regularization: Dropout(0.4), L2(1e-4), label_smoothing=0.1
- EarlyStopping(start_from_epoch=100, patience=15, restore_best_weights=True)
- Resumable via models/checkpoint_latest_resnet.keras + outputs/resnet/training_log.csv
"""

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from preprocess import MODEL_NAME, create_datasets, get_preprocess_fn

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_RESNET_DIR = PROJECT_ROOT / "outputs" / "resnet"

STAGE1_EPOCHS = 10
TOTAL_EPOCHS = 105


def build_resnet_model(num_classes: int = 6):
    base_model = ResNet50(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizers.l2(1e-4),
        name="predictions",
    )(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="resnet50_105ep")
    return model, base_model


def train():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_RESNET_DIR.mkdir(parents=True, exist_ok=True)

    preprocess_fn = get_preprocess_fn(MODEL_NAME)
    train_ds, val_ds, _, class_names = create_datasets(preprocess_fn=preprocess_fn)
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    best_path = MODELS_DIR / "best_model_resnet.keras"
    latest_path = MODELS_DIR / "checkpoint_latest_resnet.keras"
    csv_path = OUTPUTS_RESNET_DIR / "training_log.csv"
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

    t_start = time.perf_counter()

    initial_epoch = 0
    if csv_path.exists() and latest_path.exists():
        with open(csv_path, "r") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        completed = max(0, len(lines) - 1)
        if completed > 0:
            initial_epoch = completed
            print(f"Resuming ResNet50 from global epoch {initial_epoch}...")

    if initial_epoch < STAGE1_EPOCHS:
        model, base_model = build_resnet_model(len(class_names))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        cb1 = [
            ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True, verbose=1),
            ModelCheckpoint(str(latest_path), save_best_only=False, verbose=0),
            CSVLogger(str(csv_path), append=(initial_epoch > 0)),
        ]
        print(f"\n=== STAGE 1 (Epochs {initial_epoch + 1}..{STAGE1_EPOCHS}, lr=1e-3) ===")
        model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=initial_epoch,
            epochs=STAGE1_EPOCHS,
            callbacks=cb1,
            verbose=2,
        )
        initial_epoch = STAGE1_EPOCHS
    else:
        model = tf.keras.models.load_model(latest_path)
        base_model = model.get_layer("resnet50")

    # Stage 2: Unfreeze conv5_block* only, keep BatchNormalization frozen
    base_model.trainable = True
    for layer in base_model.layers:
        if layer.name.startswith("conv5_block") and not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb2 = [
        ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True, verbose=1),
        ModelCheckpoint(str(latest_path), save_best_only=False, verbose=0),
        EarlyStopping(
            monitor="val_loss",
            start_from_epoch=100,
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        CSVLogger(str(csv_path), append=True),
    ]
    print(f"\n=== STAGE 2 (Epochs {initial_epoch + 1}..{TOTAL_EPOCHS}, lr=1e-5) ===")
    model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=initial_epoch,
        epochs=TOTAL_EPOCHS,
        callbacks=cb2,
        verbose=2,
    )

    total_sec = time.perf_counter() - t_start
    print(f"\nResNet50 105-Epoch Training Complete! Total time: {total_sec / 60:.2f} minutes.")
    with open(OUTPUTS_RESNET_DIR / "train_meta.json", "w") as f:
        json.dump({"model": MODEL_NAME, "total_time_min": round(total_sec / 60, 2)}, f, indent=2)


if __name__ == "__main__":
    train()
