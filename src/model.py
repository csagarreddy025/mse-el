"""
Phase 3: Model Architecture (MobileNetV2 Transfer Learning)
---------------------------------------------------------
Builds a CNN classifier using MobileNetV2 pre-trained on ImageNet
as a frozen feature extractor, followed by a custom classification head:
GlobalAveragePooling2D -> Dropout -> Dense(6, softmax).
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_model(num_classes: int = 6, dropout_rate: float = 0.3, learning_rate: float = 1e-3):
    """
    Build Stage 1 model with a frozen MobileNetV2 base.
    Returns: (model, base_model)
    """
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze the pre-trained base so only our new classification head trains in Stage 1
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="input_image")
    # training=False keeps BatchNormalization layers in inference mode
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_metal_defects")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    fine_tune_at: int = 100,
    learning_rate: float = 1e-5,
):
    """
    Unfreeze MobileNetV2 layers from `fine_tune_at` onward for Stage 2 fine-tuning.
    BatchNormalization layers remain frozen to preserve pre-trained feature statistics.
    """
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers[fine_tune_at:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model, base_model = build_model()
    print(f"Total layers in MobileNetV2 base: {len(base_model.layers)}")
    model.summary()
