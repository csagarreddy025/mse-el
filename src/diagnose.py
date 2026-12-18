"""Inspect split overlap and look at raw classifier scores on unfamiliar inputs."""

import argparse
import numpy as np
from PIL import Image

if __package__:
    from .data_prep import DATA_DIR, audit_splits
else:
    from data_prep import DATA_DIR, audit_splits


def check_split_leakage(data_dir=DATA_DIR):
    counts, unique, cross_split, within_split = audit_splits(data_dir)
    print("Split audit (exact grayscale pixels at original dimensions)")
    for split, count in counts.items():
        print(f"  {split}: {count} files")
    print(f"{sum(counts.values())} images, {unique} unique grayscale images.")
    print(f"Cross-split duplicate groups: {len(cross_split)}")
    for group in cross_split:
        print("  " + " = ".join(path.as_posix() for path in group))
    print(f"Within-split duplicate groups: {len(within_split)}")
    for group in within_split:
        print("  " + " = ".join(path.as_posix() for path in group))

    test_groups = sum(any(path.parts[0] == "test" for path in group) for group in cross_split)
    print(f"Cross-split groups involving test: {test_groups}")


def get_ood_samples(n_samples: int = 25, cifar10: bool = False):
    """Use local synthetic examples by default. Download CIFAR-10 on request."""
    if cifar10:
        from tensorflow.keras.datasets import cifar10 as cifar10_data

        (_, _), (x_test, y_test) = cifar10_data.load_data()
        cifar_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        samples = []
        for i in range(n_samples):
            img = Image.fromarray(x_test[i])
            lbl = f"cifar10_{cifar_names[int(y_test[i][0])]}"
            samples.append((lbl, img))
        return "CIFAR-10", samples
    rng = np.random.default_rng(123)
    samples = []
    for i in range(n_samples):
        if i < 8:
            arr = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            lbl = f"proc_noise_{i}"
        elif i < 16:
            grad = np.linspace(0, 255, 224, dtype=np.uint8)
            arr = np.tile(grad, (224, 1))
            arr = np.stack([arr, np.flipud(arr), arr], axis=-1)
            lbl = f"proc_gradient_{i}"
        else:
            arr = np.zeros((224, 224, 3), dtype=np.uint8)
            step = 16 + (i - 16) * 4
            arr[::step, :] = 255
            arr[:, ::step] = 255
            lbl = f"proc_grid_{i}"
        samples.append((lbl, Image.fromarray(arr)))
    return "Procedural OOD", samples


def test_ood_overconfidence(cifar10: bool = False):
    if __package__:
        from .pipeline import ModelAssetsError, load_model_and_gate
        from .preprocess import prepare_image
    else:
        from pipeline import ModelAssetsError, load_model_and_gate
        from preprocess import prepare_image

    print("\n" + "=" * 60)
    print("RAW CLASSIFIER SCORES ON 25 UNFAMILIAR INPUTS (GATE BYPASSED)")
    print("=" * 60)
    try:
        model, _, _, class_names = load_model_and_gate()
    except ModelAssetsError as exc:
        raise SystemExit(str(exc)) from exc

    source_name, samples = get_ood_samples(25, cifar10=cifar10)
    print(f"  OOD Source: {source_name} ({len(samples)} images)")

    confs = []
    for lbl, pil_img in samples:
        _, model_input = prepare_image(pil_img)
        probs = np.asarray(model(model_input[None, ...], training=False))[0]
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx]) * 100.0
        confs.append(conf)
        print(f"    {lbl:20s} -> {class_names[pred_idx]:15s} ({conf:6.2f}%)")

    print(f"\n  Summary: min={min(confs):.2f}%, mean={np.mean(confs):.2f}%, max={max(confs):.2f}%")
    print(f"  OOD images with >= 80% confidence: {sum(c >= 80 for c in confs)} / {len(confs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cifar10", action="store_true", help="Download CIFAR-10 for the raw-score diagnostic.")
    modes.add_argument("--splits-only", action="store_true", help="Audit local splits without loading any model.")
    args = parser.parse_args()
    try:
        check_split_leakage()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise SystemExit(str(exc)) from exc
    if not args.splits_only:
        test_ood_overconfidence(cifar10=args.cifar10)
