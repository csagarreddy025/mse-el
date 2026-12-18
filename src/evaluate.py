"""Evaluate the shipped model and saved rejection gate on the project's test split."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

if __package__:
    from .data_prep import IMAGE_EXTS
    from .gate import check_input_validity, generate_heldout_ood, summarize_synthetic_rejections
    from .pipeline import ModelAssetsError, UNFAMILIAR_IMAGE_REASON, load_model_and_gate, score_batch
    from .preprocess import prepare_image
else:
    from data_prep import IMAGE_EXTS
    from gate import check_input_validity, generate_heldout_ood, summarize_synthetic_rejections
    from pipeline import ModelAssetsError, UNFAMILIAR_IMAGE_REASON, load_model_and_gate, score_batch
    from preprocess import prepare_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "data" / "test"
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "evaluation"


@dataclass(frozen=True)
class SampleResult:
    path: str
    actual: int
    predicted: int | None = None
    confidence: float | None = None
    distance: float | None = None
    rejection_reason: str | None = None


def evaluate_split(test_dir, feat_model, gate, class_names, batch_size=8):
    """Score only the test split, in model class order, without generating heatmaps."""
    samples = []
    for label, name in enumerate(class_names):
        paths = sorted(p for p in (test_dir / name).glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise ValueError(f"No test images found in {test_dir / name}")
        samples.extend((path, label) for path in paths)

    results = []
    for start in range(0, len(samples), batch_size):
        prepared = []
        for path, label in samples[start:start + batch_size]:
            relative = path.relative_to(test_dir).as_posix()
            try:
                with Image.open(path) as image:
                    image.load()
                    valid, reason = check_input_validity(image)
                    if valid:
                        _, model_input = prepare_image(image)
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"Cannot read test image {relative}: {exc}") from exc

            if valid:
                prepared.append((relative, label, model_input))
            else:
                results.append(SampleResult(relative, label, rejection_reason=reason))

        if prepared:
            batch = np.stack([item[2] for item in prepared])
            probs, distances, accepted = score_batch(feat_model, gate, batch)
            for (path, label, _), scores, distance, passes in zip(prepared, probs, distances, accepted):
                index = int(scores.argmax())
                results.append(
                    SampleResult(
                        path, label, index, float(scores[index]), float(distance),
                        None if passes else UNFAMILIAR_IMAGE_REASON,
                    )
                )
    return results


def summarize(results, class_names):
    scored = [sample for sample in results if sample.predicted is not None]
    accepted = [sample for sample in scored if sample.rejection_reason is None]
    raw_correct = sum(sample.actual == sample.predicted for sample in scored)
    accepted_correct = sum(sample.actual == sample.predicted for sample in accepted)
    actual = [sample.actual for sample in scored]
    predicted = [sample.predicted for sample in scored]
    labels = list(range(len(class_names)))
    report = classification_report(
        actual, predicted, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    by_class = {}
    for label, name in enumerate(class_names):
        row = [sample for sample in results if sample.actual == label]
        shown = sum(sample.rejection_reason is None for sample in row)
        by_class[name] = {
            "total": len(row),
            "raw_correct": sum(sample.actual == sample.predicted for sample in row),
            "accepted": shown,
            "withheld": len(row) - shown,
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
        }
    return {
        "total": len(results),
        "scored": len(scored),
        "invalid": len(results) - len(scored),
        "raw_correct": raw_correct,
        "raw_accuracy": raw_correct / len(scored) if scored else None,
        "macro_f1": report["macro avg"]["f1-score"] if scored else None,
        "accepted": len(accepted),
        "accepted_correct": accepted_correct,
        "coverage": len(accepted) / len(results) if results else None,
        "accuracy_among_accepted": accepted_correct / len(accepted) if accepted else None,
        "distance_rejections": len(scored) - len(accepted),
        "per_class": by_class,
        "rejected": [
            {"path": sample.path, "reason": sample.rejection_reason, "distance": sample.distance}
            for sample in results if sample.rejection_reason is not None
        ],
    }


def save_raw_plots(results, class_names, test_dir, output_dir):
    scored = [sample for sample in results if sample.predicted is not None]
    cm = confusion_matrix(
        [s.actual for s in scored], [s.predicted for s in scored], labels=range(len(class_names))
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("Raw classifier confusion matrix (before rejection)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(output_dir / "raw_confusion_matrix.png", dpi=150)
    plt.close(fig)

    errors = [s for s in scored if s.predicted != s.actual][:9]
    error_path = output_dir / "misclassified_samples.png"
    if not errors:
        error_path.unlink(missing_ok=True)
        return
    rows = (len(errors) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(11, 3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, error in zip(axes.flat, errors):
        with Image.open(test_dir / error.path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(
            f"True: {class_names[error.actual]}\n"
            f"Pred: {class_names[error.predicted]} ({error.confidence:.1%})"
        )
    fig.tight_layout()
    fig.savefig(error_path, dpi=150)
    plt.close(fig)


def percentage(value):
    return "unavailable" if value is None else f"{value:.2%}"


def evaluate_synthetic_gate(feat_model, gate, batch_size=8):
    """Score synthetic patterns with the already fitted gate."""
    images = generate_heldout_ood()
    accepted = []
    for start in range(0, len(images), batch_size):
        batch = np.stack([prepare_image(image)[1] for image in images[start:start + batch_size]])
        _, _, passes = score_batch(feat_model, gate, batch)
        accepted.extend(passes)
    return summarize_synthetic_rejections(images, accepted)


def evaluate(test_dir=TEST_DIR, output_dir=OUTPUTS_DIR):
    _, feat_model, gate, class_names = load_model_and_gate()
    results = evaluate_split(test_dir, feat_model, gate, class_names)
    report = summarize(results, class_names)
    report["gate_threshold"] = gate.threshold
    synthetic = evaluate_synthetic_gate(feat_model, gate)
    report["synthetic_rejection_check"] = synthetic

    output_dir.mkdir(parents=True, exist_ok=True)
    save_raw_plots(results, class_names, test_dir, output_dir)
    report_path = output_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Raw classifier accuracy: {report['raw_correct']}/{report['scored']} ({percentage(report['raw_accuracy'])})")
    print(f"Results shown: {report['accepted']}/{report['total']} ({percentage(report['coverage'])})")
    print(f"Accuracy among shown results: {percentage(report['accuracy_among_accepted'])}")
    for name, row in report["per_class"].items():
        print(f"  {name}: {row['accepted']}/{row['total']} shown, {row['withheld']} withheld")
    print(
        f"Synthetic patterns: {synthetic['accepted_trials']}/{synthetic['trials']} trials accepted, "
        f"{synthetic['accepted_unique_images']}/{synthetic['unique_images']} distinct images accepted."
    )
    print(f"Saved {report_path}")


if __name__ == "__main__":
    try:
        evaluate()
    except (ModelAssetsError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
