# AI-Based Detection of Surface Defects in Metal Components

A deep learning project that classifies metal surface images into **6 defect classes** (**Crazing**, **Inclusion**, **Patches**, **Pitted Surface**, **Rolled-in Scale**, **Scratches**) using **ResNet50 transfer learning** (benchmarked against MobileNetV2), **shared grayscale preprocessing**, a **3-layer out-of-domain (OOD) rejection gate**, **Grad-CAM explainability**, and a **3-panel, single-screen X/Twitter dark-mode Streamlit dashboard**.

---

## Project Structure

```text
mseproj/
├── .streamlit/config.toml       # Light theme config for consistent custom CSS
├── archive(1)/                  # Original NEU-DET dataset (untouched)
├── data/{train,val,test}/       # Stratified 70/15/15 split (1,260 / 270 / 270)
├── models/
│   ├── best_model.keras         # Final grayscale-trained MobileNetV2 model
│   ├── gate_params.npz          # Calibrated Mahalanobis OOD gate (threshold 69.48)
│   ├── class_names.json         # Class index mapping
│   └── mobilenetv2_baseline/    # Backed-up RGB baseline model
├── outputs/
│   ├── baseline/                # Backed-up RGB baseline plots & history
│   ├── gate/                    # Gate ROC curve & metrics JSON
│   ├── grayscale_augmentation_samples.png
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── gradcam_samples.png
│   └── benchmark_results.json
├── src/
│   ├── data_prep.py             # Dataset inspection & stratified split
│   ├── preprocess.py            # Shared to_grayscale_3ch() + train augmentation
│   ├── model.py                 # MobileNetV2 + GAP + Dropout(0.3) + Dense(6, softmax)
│   ├── benchmark.py             # Candidate CNN comparison on grayscale splits
│   ├── train.py                 # Two-stage training (head + fine-tuning)
│   ├── evaluate.py              # Held-out test evaluation & plots
│   ├── gradcam.py               # Grad-CAM heatmap generation (out_relu, 7x7)
│   ├── gate.py                  # 3-layer OOD gate calibration & evaluation
│   └── pipeline.py              # Unified analyze() entry point
├── app.py                       # 3-panel, no-scroll Streamlit dashboard (V2)
├── requirements.txt
└── README.md
```

---

## Setup & Commands

```powershell
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Prepare dataset (70/15/15 stratified split)
.\venv\Scripts\python src\data_prep.py

# 3. Benchmark candidate CNNs (validation set)
.\venv\Scripts\python src\benchmark.py

# 4. Evaluate best_model.keras on held-out test set
.\venv\Scripts\python src\evaluate.py

# 5. Calibrate & evaluate the 3-layer OOD rejection gate
.\venv\Scripts\python src\gate.py

# 6. Test Grad-CAM explainability
.\venv\Scripts\python src\gradcam.py

# 7. Launch the 3-panel Streamlit dashboard
.\venv\Scripts\streamlit run app.py
```

---

## Key Results

### Classifier (Held-Out Test Set: 270 Images)
- **MobileNetV2 Baseline (105 ep):** **100.00%** test accuracy (`2.27M` params, `22.85 MB`, `77.02 ms/img` CPU).
- **Final ResNet50 (105 ep, `models/best_model.keras`):** **100.00%** test accuracy (270/270, 0 misclassified, Macro F1 = `1.0000`, `23.60M` params, `204.85 MB`, `338.20 ms/img` CPU, best epoch `83`).

### 3-Layer OOD Rejection Gate (NEU Test 270 vs. 40 Held-Out Procedural OOD)
- **AUROC (Mahalanobis, 2048-D):** **`1.0000`** (vs. Max-Softmax `0.7016`)
- **NEU Test True-Accept Rate:** **`92.96%`** (at 95th-percentile val threshold `79.29`)
- **OOD False-Accept Rate:** **`0.0%`** (0 / 40 OOD images accepted)

---

## Honest Limitations
- **No defect-free class:** NEU-DET has no clean-metal class, so the system cannot decide *"defective vs. clean metal"*—only *"looks like a NEU-style defect image vs. not"*.
- **Grad-CAM resolution:** `out_relu` is `7×7` for a `224×224` input, so heatmaps are coarse approximations rather than pixel-accurate segmentation.
- **Near-OOD cases:** Real-world photos of clean/rusty metal or different factory lighting may still be accepted or rejected imperfectly.
