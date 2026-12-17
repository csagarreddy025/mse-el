"""
Phase 10: Benchmark Candidate CNNs on Grayscale Pipeline
--------------------------------------------------------
Benchmarks MobileNetV2, EfficientNetB0, ResNet50V2, and ConvNeXtTiny
on the exact same grayscale train/val splits, using each model's
correct preprocessing function, two-stage training, and callbacks.
Selects the winner on VALIDATION metrics only (test set untouched).
"""

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    ConvNeXtTiny,
    EfficientNetB0,
    MobileNetV2,
    ResNet50V2,
    convnext,
    efficientnet,
    mobilenet_v2,
    resnet_v2,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from preprocess import create_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CANDIDATES = {
    "MobileNetV2": {
        "builder": MobileNetV2,
        "preprocess": mobilenet_v2.preprocess_input,
    },
    "EfficientNetB0": {
        "builder": EfficientNetB0,
        "preprocess": efficientnet.preprocess_input,
    },
    "ResNet50V2": {
        "builder": ResNet50V2,
        "preprocess": resnet_v2.preprocess_input,
    },
    "ConvNeXtTiny": {
        "builder": ConvNeXtTiny,
        "preprocess": convnext.preprocess_input,
    },
}


def build_candidate(builder_fn, num_classes: int = 6):
    base_model = builder_fn(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_top_layers(model, base_model, fraction: float = 0.3):
    base_model.trainable = True
    fine_tune_at = int(len(base_model.layers) * (1.0 - fraction))
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers[fine_tune_at:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def measure_inference_ms(model, sample_input: np.ndarray, runs: int = 20) -> float:
    # Warmup
    _ = model.predict(sample_input, verbose=0)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model.predict(sample_input, verbose=0)
    t1 = time.perf_counter()
    return ((t1 - t0) / runs) * 1000.0


def run_benchmark():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    bench_dir = MODELS_DIR / "benchmark_tmp"
    bench_dir.mkdir(parents=True, exist_ok=True)

    out_path = OUTPUTS_DIR / "benchmark_results.json"
    if out_path.exists():
        with open(out_path, "r") as f:
            results = json.load(f)
    else:
        results = []
    done_models = {r["model"] for r in results}

    for name, cfg in CANDIDATES.items():
        if name in done_models:
            print(f"\nSkipping {name} (already benchmarked).")
            continue
        print("\n" + "=" * 60)
        print(f"BENCHMARKING: {name}")
        print("=" * 60)

        train_ds, val_ds, _, class_names = create_datasets(preprocess_fn=cfg["preprocess"])
        model, base_model = build_candidate(cfg["builder"], num_classes=len(class_names))

        cb1 = [
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=cb1, verbose=2)

        unfreeze_top_layers(model, base_model, fraction=0.3)
        cb2 = [
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=cb2, verbose=2)

        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        tmp_path = bench_dir / f"{name}.keras"
        model.save(tmp_path)
        size_mb = tmp_path.stat().st_size / (1024 * 1024)

        sample_x = np.zeros((1, 224, 224, 3), dtype=np.float32)
        inf_ms = measure_inference_ms(model, sample_x, runs=20)

        entry = {
            "model": name,
            "val_accuracy": round(float(val_acc) * 100.0, 2),
            "val_loss": round(float(val_loss), 4),
            "params": int(model.count_params()),
            "size_mb": round(float(size_mb), 2),
            "inference_ms": round(float(inf_ms), 2),
        }
        results.append(entry)
        print(f"Result for {name}: {entry}")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY (VALIDATION SET ONLY)")
    print("=" * 60)
    for r in sorted(results, key=lambda x: (-x["val_accuracy"], x["val_loss"])):
        print(
            f"{r['model']:15s} | Val Acc: {r['val_accuracy']:6.2f}% | "
            f"Val Loss: {r['val_loss']:.4f} | Params: {r['params']:10,d} | "
            f"Size: {r['size_mb']:6.2f} MB | Inf: {r['inference_ms']:6.1f} ms/img"
        )


if __name__ == "__main__":
    run_benchmark()
