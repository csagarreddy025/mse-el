# Metal Surface Defect Inspector

Upload a close-up of a hot-rolled steel surface to see which of six defects the ResNet50 model recognizes. The dashboard shows the original, a Grad-CAM overlay, and scores for crazing, inclusion, patches, pitted surface, rolled-in scale, and scratches. When the image falls outside the app’s input checks, it withholds the prediction and explains why.

The examples come from the [NEU surface defect dataset](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm). The app runs locally on CPU once the dependencies and model are installed.

The EL submission includes the [project poster (PDF)](docs/steel-surface-defect-poster.pdf) and [report (DOCX)](docs/steel-surface-defect-el-report.docx).

## Run on Windows

Install Git with Git LFS and Python 3.12. In PowerShell, run the following from the folder where you want the checkout. The LFS commands fetch the one model the app uses. The model file is about 205 MiB. Allow several gigabytes of free disk space for the checkout and TensorFlow installation.

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/csagarreddy025/mse-el.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location mse-el
git lfs pull --include="models/best_model.keras"

py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\run_demo.bat
```

Open the [local dashboard](http://127.0.0.1:8501). On subsequent launches, double-click `run_demo.bat` in the checkout. Press Ctrl+C in the launch window to stop the app. If the app reports a Git LFS pointer, run the model download command above from the repository root.

## Try two test images

| File under `data/test/` | What to expect |
| --- | --- |
| `Crazing/crazing_110.jpg` | Crazing at about 91.03% model score. Move the opacity slider to see the regions influencing the prediction. |
| `Scratches/scratches_100.jpg` | Prediction withheld. It is a genuine scratch with a feature distance above the saved limit. |

Images must be at least 64 pixels in both dimensions and have an aspect ratio of 4:1 or less. The classifier processes a 224×224 grayscale copy using ResNet50 preprocessing. The gate compares the model’s 2,048 pooled features to the training examples using Mahalanobis distance. A distance above about 79.29 withholds the prediction. A model score below 75% adds a warning to a passing prediction.

Grad-CAM uses the 7×7 `conv5_block3_out` feature map to show coarse regions influencing the predicted label. The scores rank the six known defects, and the dataset has no clean-metal class. These examples and measurements describe the supplied test split. Performance on other materials, lighting conditions, or cameras needs separate validation.

## Evaluate the shipped model

Run the following after setup. The evaluator uses the saved model and rejection parameters, and writes a JSON report and raw confusion matrix under `outputs/evaluation/`. The split audit reads the three existing folders.

```powershell
.\venv\Scripts\python.exe src\evaluate.py
.\venv\Scripts\python.exe src\diagnose.py --splits-only
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

| True class | Correct before filtering | Predictions shown | Withheld |
| --- | ---: | ---: | ---: |
| Crazing | 45/45 | 45 | 0 |
| Inclusion | 45/45 | 43 | 2 |
| Patches | 45/45 | 44 | 1 |
| Pitted Surface | 45/45 | 44 | 1 |
| Rolled-in Scale | 45/45 | 44 | 1 |
| Scratches | 45/45 | 31 | 14 |
| **Total** | **270/270** | **251** | **19** |

The raw classifier got 270 of 270 labels right. The dashboard showed 251 of 270 predictions (92.96% coverage), and all 251 shown labels were correct. The gate accepted zero of 40 synthetic trials, covering 31 distinct noise, gradient, grid, and wave images. Real clean metal and ordinary photos need their own tests.

The supplied training and validation splits share one exact duplicate pair (`Patches/patches_101.jpg` and `Patches/patches_105.jpg` respectively). The audit found zero exact cross-split duplicates involving test. The check covers identical grayscale pixels at their original dimensions. Near-duplicates remain unmeasured.

## Source and training files

- `app.py` and `run_demo.bat` handle local use.
- `src/preprocess.py`, `src/pipeline.py`, `src/gate.py`, and `src/gradcam.py` handle inference and explanations.
- `src/evaluate.py` and `src/diagnose.py` evaluate the shipped assets and audit the dataset.
- `models/best_model.keras`, `models/class_names.json`, and `models/gate_params.npz` are the matched inference assets.

Use the training and calibration scripts in a separate experimental checkout. Older MobileNetV2 scripts target a different architecture, and `src/gate.py` recalibrates and writes the saved gate. To prepare a fresh split for a future training run, choose an unused output directory with `.\venv\Scripts\python.exe src\data_prep.py --output-dir data_rebuilt`. Grouping identical images keeps future splits disjoint by exact content.
