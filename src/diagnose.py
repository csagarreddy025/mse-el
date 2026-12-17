"""Inspect split overlap and look at raw classifier scores on unfamiliar inputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

if __package__:
    from .pipeline import ModelAssetsError, load_model_and_gate
    from .preprocess import prepare_image
else:
    from pipeline import ModelAssetsError, load_model_and_gate
    from preprocess import prepare_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def check_split_leakage():
    print("=" * 60)
    print("1. SPLIT HASH & LEAKAGE CHECK")
    print("=" * 60)
    split_hashes = {}
    for split in ("train", "val", "test"):
        files = list((DATA_DIR / split).rglob("*.jpg"))
        hashes = {md5_file(p) for p in files}
        split_hashes[split] = hashes
        print(f"  {split:5s}: {len(files)} files, {len(hashes)} unique MD5 hashes")

    tv = split_hashes["train"] & split_hashes["val"]
    tt = split_hashes["train"] & split_hashes["test"]
    vt = split_hashes["val"] & split_hashes["test"]
    print(f"  Overlap train & val : {len(tv)}")
    print(f"  Overlap train & test: {len(tt)}")
    print(f"  Overlap val   & test: {len(vt)}")


def get_ood_samples(n_samples: int = 25, cifar10: bool = False):
    """Use local synthetic examples by default. Download CIFAR-10 on request."""
    if cifar10:
        (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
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
    print("\n" + "=" * 60)
    print("RAW CLASSIFIER SCORES ON 25 UNFAMILIAR INPUTS (GATE BYPASSED)")
    print("=" * 60)
    model, _, _, class_names = load_model_and_gate()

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
    parser.add_argument("--cifar10", action="store_true", help="Download CIFAR-10 for the raw-score diagnostic.")
    args = parser.parse_args()
    check_split_leakage()
    try:
        test_ood_overconfidence(cifar10=args.cifar10)
    except ModelAssetsError as exc:
        raise SystemExit(str(exc)) from exc
