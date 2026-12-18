"""Check input dimensions and compare ResNet50 features to the saved NEU gate."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

if __package__:
    from .data_prep import pixel_fingerprint
    from .preprocess import prepare_image
else:
    from data_prep import pixel_fingerprint
    from preprocess import prepare_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_GATE_DIR = PROJECT_ROOT / "outputs" / "gate"

MIN_DIM = 64
MAX_ASPECT_RATIO = 4.0


def check_input_validity(pil_image: Image.Image) -> tuple[bool, str]:
    """Layer 1: Fast rule-based checks on image dimensions and aspect ratio."""
    w, h = pil_image.size
    if min(w, h) < MIN_DIM:
        return False, f"Image too small ({w}×{h} px). Minimum {MIN_DIM}×{MIN_DIM} px required."
    aspect = max(w / h, h / w)
    if aspect > MAX_ASPECT_RATIO:
        return False, f"Extreme aspect ratio ({aspect:.1f}:1). Upload a closer, roughly square crop."
    return True, "OK"


class FeatureGate:
    """Layer 2: Class-conditional Mahalanobis distance OOD gate."""

    def __init__(self, means: np.ndarray, precision: np.ndarray, threshold: float):
        self.means = means          # (class_count, feature_count)
        self.precision = precision  # (feature_count, feature_count)
        self.threshold = float(threshold)

    def score_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute minimum Mahalanobis distance across all classes for each embedding."""
        dists = []
        for c in range(self.means.shape[0]):
            diff = embeddings - self.means[c]
            # (N, D) @ (D, D) * (N, D) -> sum over D
            d2 = np.sum((diff @ self.precision) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(d2, 0.0)))
        return np.min(np.vstack(dists), axis=0)

    def is_in_domain(self, embedding: np.ndarray) -> tuple[bool, float]:
        dist = float(self.score_embeddings(embedding.reshape(1, -1))[0])
        return bool(self.accepts(dist)), dist

    def accepts(self, distances: np.ndarray | float) -> np.ndarray | np.bool_:
        """Compare distances to the saved threshold before display rounding."""
        return np.asarray(distances, dtype=np.float64) <= self.threshold

    def save(self, path: Path):
        np.savez(path, means=self.means, precision=self.precision, threshold=np.array([self.threshold]))

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["means"], data["precision"], float(data["threshold"].item()))


def build_feature_extractor(model: tf.keras.Model) -> tf.keras.Model:
    """Extract pooled features and class scores from the same forward pass."""
    return tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer("global_avg_pool").output, model.output],
    )


def extract_split_features(feat_model: tf.keras.Model, split_dir: Path, class_names: list[str]):
    """Load all images in a split directory and extract features."""
    embs, probs_list, labels = [], [], []
    for cls_idx, cls_name in enumerate(class_names):
        for img_path in sorted((split_dir / cls_name).glob("*")):
            with Image.open(img_path) as image:
                _, model_input = prepare_image(image)
            emb, probs = feat_model.predict(model_input[None, ...], verbose=0)
            embs.append(emb[0])
            probs_list.append(probs[0])
            labels.append(cls_idx)
    return np.vstack(embs), np.vstack(probs_list), np.array(labels)


def generate_heldout_ood(n_samples: int = 40):
    """Reproduce the original sequence of noise, gradients, grids and waves."""
    rng = np.random.default_rng(999)
    samples = []
    for i in range(n_samples):
        if i < 10:
            arr = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        elif i < 20:
            g = np.linspace(0, 255, 224, dtype=np.uint8)
            arr = np.stack([np.tile(g, (224, 1))] * 3, axis=-1)
        elif i < 30:
            arr = np.zeros((224, 224, 3), dtype=np.uint8)
            step = 8 + (i - 20) * 4
            arr[::step, :] = 255
            arr[:, ::step] = 255
        else:
            x = np.linspace(0, 8 * np.pi, 224)
            wave = ((np.sin(x + i) + 1) * 127.5).astype(np.uint8)
            arr = np.stack([np.tile(wave, (224, 1))] * 3, axis=-1)
        samples.append(Image.fromarray(arr))
    return samples


def summarize_synthetic_rejections(images, accepted):
    """Report both trial counts and counts of distinct grayscale inputs."""
    trials = 0
    accepted_trials = 0
    unique_images = set()
    accepted_images = set()
    for image, passes in zip(images, accepted, strict=True):
        digest = pixel_fingerprint(image)
        unique_images.add(digest)
        trials += 1
        if passes:
            accepted_trials += 1
            accepted_images.add(digest)
    return {
        "trials": trials,
        "accepted_trials": accepted_trials,
        "unique_images": len(unique_images),
        "accepted_unique_images": len(accepted_images),
    }


def calibrate_and_evaluate():
    import matplotlib.pyplot as plt
    from sklearn.covariance import LedoitWolf
    from sklearn.metrics import roc_auc_score, roc_curve

    OUTPUTS_GATE_DIR.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(MODELS_DIR / "best_model.keras")
    with open(MODELS_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)

    feat_model = build_feature_extractor(model)

    print("Extracting TRAIN embeddings (1,260 images)...")
    train_emb, _, train_y = extract_split_features(feat_model, DATA_DIR / "train", class_names)

    # Fit per-class means and shared Ledoit-Wolf precision matrix
    means = np.vstack([train_emb[train_y == c].mean(axis=0) for c in range(len(class_names))])
    centered = np.vstack([train_emb[train_y == c] - means[c] for c in range(len(class_names))])
    lw = LedoitWolf().fit(centered)
    precision = lw.precision_

    print("Calibrating threshold on VAL embeddings (270 images, 95% target recall)...")
    val_emb, _, _ = extract_split_features(feat_model, DATA_DIR / "val", class_names)
    temp_gate = FeatureGate(means, precision, threshold=0.0)
    val_dists = temp_gate.score_embeddings(val_emb)
    threshold = float(np.percentile(val_dists, 95))

    gate = FeatureGate(means, precision, threshold)
    gate.save(MODELS_DIR / "gate_params.npz")
    print(f"Saved gate_params.npz (Mahalanobis 95th-percentile threshold = {threshold:.2f})")

    # Evaluate on held-out TEST (270) vs 40 OOD images
    print("Evaluating on NEU TEST (270) vs OOD (40)...")
    test_emb, test_probs, _ = extract_split_features(feat_model, DATA_DIR / "test", class_names)
    test_dists = gate.score_embeddings(test_emb)

    ood_imgs = generate_heldout_ood(40)
    ood_embs, ood_probs = [], []
    for img in ood_imgs:
        _, model_input = prepare_image(img)
        e, p = feat_model.predict(model_input[None, ...], verbose=0)
        ood_embs.append(e[0])
        ood_probs.append(p[0])
    ood_embs = np.vstack(ood_embs)
    ood_probs = np.vstack(ood_probs)
    ood_dists = gate.score_embeddings(ood_embs)

    # Labels: 1 = in-domain (NEU), 0 = OOD
    y_true = np.concatenate([np.ones(len(test_dists)), np.zeros(len(ood_dists))])

    # Compare 3 OOD scores (higher = more in-domain)
    mahal_scores = -np.concatenate([test_dists, ood_dists])
    softmax_scores = np.concatenate([np.max(test_probs, axis=1), np.max(ood_probs, axis=1)])
    # Negative entropy of the class scores.
    all_probs = np.vstack([test_probs, ood_probs])
    entropy_scores = np.sum(all_probs * np.log(np.clip(all_probs, 1e-8, 1.0)), axis=1)

    auroc_mahal = roc_auc_score(y_true, mahal_scores)
    auroc_softmax = roc_auc_score(y_true, softmax_scores)
    auroc_entropy = roc_auc_score(y_true, entropy_scores)

    true_accept = float(np.mean(gate.accepts(test_dists)) * 100.0)
    synthetic = summarize_synthetic_rejections(ood_imgs, gate.accepts(ood_dists))
    false_accept = 100.0 * synthetic["accepted_trials"] / synthetic["trials"]

    metrics = {
        "threshold_95pct_val": round(threshold, 2),
        "auroc_mahalanobis": round(float(auroc_mahal), 4),
        "auroc_max_softmax": round(float(auroc_softmax), 4),
        "auroc_neg_entropy": round(float(auroc_entropy), 4),
        "neu_test_true_accept_pct": round(true_accept, 2),
        "ood_false_accept_pct": round(false_accept, 2),
        "synthetic_rejection_check": synthetic,
    }
    with open(OUTPUTS_GATE_DIR / "gate_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot ROC curve
    fpr_m, tpr_m, _ = roc_curve(y_true, mahal_scores)
    fpr_s, tpr_s, _ = roc_curve(y_true, softmax_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_m, tpr_m, label=f"Mahalanobis (AUROC = {auroc_mahal:.4f})", linewidth=2)
    ax.plot(fpr_s, tpr_s, label=f"Max-Softmax (AUROC = {auroc_softmax:.4f})", linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_title("Gate ROC curve (NEU test vs. synthetic images)", fontweight="bold")
    ax.set_xlabel("False Positive Rate (OOD Accepted)")
    ax.set_ylabel("True Positive Rate (NEU Accepted)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_GATE_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    print("\n" + "=" * 60)
    print("GATE EVALUATION SUMMARY")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    calibrate_and_evaluate()
