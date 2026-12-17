"""
Phase 14: Model & Pipeline Diagnosis
------------------------------------
1. Verifies zero MD5 hash overlap across data/{train,val,test}.
2. Checks training_history.json for overfitting (train vs val gap).
3. Runs 25 out-of-domain (OOD) images through models/best_model.keras
   and records softmax predictions & confidences to demonstrate the
   closed-set overconfidence problem.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from preprocess import to_grayscale_3ch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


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


def check_overfitting():
    print("\n" + "=" * 60)
    print("2. OVERFITTING CHECK (training_history.json)")
    print("=" * 60)
    hist_path = OUTPUTS_DIR / "training_history.json"
    if not hist_path.exists():
        print("  training_history.json not found.")
        return
    with open(hist_path, "r") as f:
        h = json.load(f)
    print(f"  Final Train Acc : {h['accuracy'][-1]*100:.2f}% | Val Acc : {h['val_accuracy'][-1]*100:.2f}%")
    print(f"  Final Train Loss: {h['loss'][-1]:.4f}  | Val Loss: {h['val_loss'][-1]:.4f}")


def get_ood_samples(n_samples: int = 25):
    """Try CIFAR-10; if offline/unavailable, generate diverse procedural OOD images."""
    try:
        (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        cifar_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        samples = []
        for i in range(n_samples):
            img = Image.fromarray(x_test[i])
            lbl = f"cifar10_{cifar_names[int(y_test[i][0])]}"
            samples.append((lbl, img))
        return "CIFAR-10", samples
    except Exception as e:
        print(f"  (CIFAR-10 unavailable: {e}; using 25 procedural OOD images)")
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


def test_ood_overconfidence():
    print("\n" + "=" * 60)
    print("3. CLOSED-SET OOD OVERCONFIDENCE TEST (25 OOD IMAGES)")
    print("=" * 60)
    model = tf.keras.models.load_model(MODELS_DIR / "best_model.keras")
    with open(MODELS_DIR / "class_names.json", "r") as f:
        class_names = json.load(f)

    source_name, samples = get_ood_samples(25)
    print(f"  OOD Source: {source_name} ({len(samples)} images)")

    confs = []
    for lbl, pil_img in samples:
        arr = to_grayscale_3ch(pil_img)
        batch = preprocess_input(np.expand_dims(arr, axis=0))
        probs = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx]) * 100.0
        confs.append(conf)
        print(f"    {lbl:20s} -> {class_names[pred_idx]:15s} ({conf:6.2f}%)")

    print(f"\n  Summary: min={min(confs):.2f}%, mean={np.mean(confs):.2f}%, max={max(confs):.2f}%")
    print(f"  OOD images with >= 80% confidence: {sum(c >= 80 for c in confs)} / {len(confs)}")


if __name__ == "__main__":
    check_split_leakage()
    check_overfitting()
    test_ood_overconfidence()
