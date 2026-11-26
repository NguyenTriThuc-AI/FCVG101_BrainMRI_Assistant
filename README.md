
# FCVG101 Brain MRI Visual Inspection Assistant

A coursework prototype for **FCVG101 – Introduction to Computer Vision**. This project combines classical image processing, a compact CNN for four-class brain MRI classification, camera calibration, and a Streamlit interface.

> **Important:** This is an educational prototype, not a medical device. Its predictions must not be used for diagnosis, screening, treatment, or clinical decisions.

## 1. Project Features

The Streamlit application provides:

- **Overview:** Image display and basic image metrics.
- **Filtering:** Box, Gaussian, and median filtering.
- **Edge Detection:** Sobel X/Y, gradient magnitude, and Canny.
- **Frequency Analysis:** FFT magnitude spectrum and low-pass filtering.
- **Feature Detection:** Harris corners and ORB/SIFT keypoints.
- **Feature Matching:** ORB/SIFT matching between two images.
- **Classification:** Four-class CNN prediction, class probabilities, and a Grad-CAM-style activation overlay.
- **Camera Calibration:** Camera intrinsics and distortion estimation from checkerboard photographs.
- **Intent Routing:** Lightweight keyword-based routing from the Overview mode.

## 2. Repository Structure

```text
FCVG101_BrainMRI_Assistant/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── app.py
│   ├── calibrate.py
│   ├── cv_pipeline.py
│   ├── intent_router.py
│   ├── prepare_dataset.py
│   └── train.py
├── tests/
│   └── test_intent_router.py
├── models/
│   └── brain_mri_cnn_expA.pth
├── data/
│   └── (local dataset; not committed)
└── outputs/
    └── (evaluation results and evidence)
```

Keep only output files that exist in the final project and are referenced by the report or useful as evidence. Do not commit duplicate ZIP archives, temporary files, virtual environments, or Python cache folders.

## 3. Dataset

**Dataset:** Brain Tumor MRI Dataset, Mendeley Data, version 1
**Source:** https://data.mendeley.com/datasets/b4jzyz8wss/1
**Original size:** 7,023 JPEG images
**Classes:** `glioma`, `meningioma`, `notumor`, `pituitary`

### Dataset Cleaning and Splitting

The preparation script:

1. Reads the official `Training` and `Testing` folders.
2. Uses MD5 hashes to identify exact duplicate files.
3. Keeps an official test copy when an exact image also occurs in training, removing the matching training copy to reduce exact-image leakage.
4. Removes redundant exact copies within each split.
5. Creates a stratified 80/20 train/validation split from the cleaned official training data using random seed 42.
6. Keeps the cleaned official test split separate.

The recorded cleaning summary reports 270 training duplicate/leakage copies and 27 duplicate test copies removed.

| Split      | Glioma | Meningioma | No tumour | Pituitary | Total |
| ---------- | -----: | ---------: | --------: | --------: | ----: |
| Train      |  1,056 |      1,064 |     1,080 |     1,152 | 4,352 |
| Validation |    265 |        267 |       270 |       288 | 1,090 |
| Test       |    299 |        304 |       381 |       300 | 1,284 |

### Expected Local Data Layout

Place the extracted dataset so that `Training` and `Testing` are directly inside `data/raw/Dataset/`:

```text
data/raw/Dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Run from the repository root:

```bash
python src/prepare_dataset.py --raw data/raw/Dataset --out data/processed --val-size 0.2 --seed 42
```

This creates:

- `data/processed/train`
- `data/processed/val`
- `data/processed/test`
- `data/processed/dataset_report.json`

The raw and processed MRI image folders are not required in GitHub. Obtain the dataset from the source above and recreate the processed folders locally.

## 4. Environment Setup

Python **3.10–3.12** is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current requirements include NumPy, OpenCV, Pillow, Matplotlib, scikit-learn, PyTorch, torchvision, and Streamlit.

If PyTorch installation fails, select a build compatible with the local operating system and hardware using the official PyTorch installation instructions.

## 5. CNN Architecture and Experiment A

The classifier is implemented in `src/train.py` and uses:

- RGB images resized to 64 × 64 pixels.
- Per-channel normalisation with mean 0.5 and standard deviation 0.5.
- Convolutional feature blocks with 8, 16, 32, and 64 channels.
- Batch normalisation, ReLU activations, and max pooling.
- Adaptive average pooling.
- Dropout and fully connected classification layers.
- Cross-entropy loss and the AdamW optimiser.
- Horizontal-flip augmentation for training images.
- Validation loss for checkpoint selection and early stopping.

### Reproduce Training

Run from the repository root after preparing the dataset:

```bash
python src/train.py --data data/processed --epochs 8 --batch-size 128 --lr 0.001 --seed 42 --subset-fraction 1.0 --output models/brain_mri_cnn_expA.pth
```

The explicit output path matches the checkpoint path loaded by `src/app.py`:

```text
models/brain_mri_cnn_expA.pth
```

The recorded Experiment A evaluation completed **7 epochs** on CPU and used the full training subset (`subset_fraction = 1.0`). The script may stop before the maximum epoch count when its early-stopping condition is met.

A new run may not reproduce identical metrics in every environment. The results below refer to the supplied Experiment A evaluation artifact.

### Experiment A Test Results

The supplied `outputs/evaluation.json` reports these results on 1,284 test images:

| Metric            |     Experiment A |
| ----------------- | ---------------: |
| Test accuracy     | **78.43%** |
| Macro precision   |           77.54% |
| Macro recall      |           78.33% |
| Macro F1-score    |           77.63% |
| Weighted F1-score |           78.05% |

Per-class results:

| Class      | Precision | Recall | F1-score | Support |
| ---------- | --------: | -----: | -------: | ------: |
| Glioma     |    76.32% | 81.94% |   79.03% |     299 |
| Meningioma |    63.77% | 55.59% |   59.40% |     304 |
| No tumour  |    89.83% | 81.10% |   85.24% |     381 |
| Pituitary  |    80.23% | 94.67% |   86.85% |     300 |

The per-class metrics, confusion matrix, dataset sizes, and training history are stored in `outputs/evaluation.json`.

The Experiment A confusion matrix is saved as:

```text
outputs/confusion_matrix_expA.png
```

### Baseline Comparison

The supplied baseline and Experiment A confusion matrices have matching test-set class supports:

- Glioma: 299
- Meningioma: 304
- No tumour: 381
- Pituitary: 300

| Measure             |    Baseline |  Experiment A |
| ------------------- | ----------: | ------------: |
| Correct predictions | 936 / 1,284 | 1,007 / 1,284 |
| Test accuracy       |      72.90% |        78.43% |

Experiment A improves accuracy by **5.53 percentage points**, corresponding to 71 additional correct predictions.

The largest recall improvement is for glioma. Meningioma remains the most challenging class, while no-tumour recall is lower than in the baseline matrix. Overall accuracy should therefore be interpreted alongside per-class metrics.

The baseline and Experiment A are treated as a comparison on the same test dataset in this project. Matching class supports alone do not establish that every individual test image is identical; retain the same split files or split provenance when reproducing the comparison.

## 6. Run the Streamlit Application

Run from the repository root:

```bash
streamlit run src/app.py
```

The application loads the model from:

```text
models/brain_mri_cnn_expA.pth
```

Upload an image and choose a task mode. Feature matching requires a second image; camera calibration requires multiple checkerboard photographs.

The upload controls list common image extensions. HEIC/HEIF decoding is not guaranteed by the current requirements file because a HEIF plugin is not included. Use JPEG or PNG for the most reliable workflow.

## 7. Camera Calibration

The recorded experiment used ten checkerboard photographs.

| Parameter                |                   Value |
| ------------------------ | ----------------------: |
| Inner-corner pattern     |                  6 × 9 |
| Assumed square size      |                   20 mm |
| Working image resolution |     1071 × 1428 pixels |
| Images used              |                      10 |
| RMS reprojection error   | **2.4736 pixels** |

The estimated camera matrix and distortion coefficients are stored in:

```text
outputs/calibration/calibration_results.json
```

The script orientation-normalises images and resizes them to a common working resolution. Focal lengths are therefore in working-resolution pixels, not native sensor pixels.

The 20 mm square size was assumed from the project checkerboard specification and was not independently measured. The RMS residual indicates an approximate calibration result, not precision-grade metrology.

This experiment demonstrates calibration of the camera used to photograph the checkerboard; it does not calibrate an MRI scanner.

### Reproduce Calibration

Place checkerboard photographs in `data/calibration/` and run:

```bash
python src/calibrate.py --images data/calibration --output outputs/calibration
```

The script defaults to 6 × 9 inner corners and 20 mm squares. Change these only if the physical checkerboard differs.

## 8. Tests

The repository includes `tests/test_intent_router.py` for the keyword-based intent-routing logic.

Run from the repository root:

```bash
python -m pytest tests/
```

Only report tests as passed after executing them in the target environment.

## 9. Output and Evidence Files

The `outputs/` directory may include:

- `evaluation.json` — Experiment A metrics, confusion matrix, training history, and dataset sizes.
- `confusion_matrix_expA.png` — Experiment A test confusion matrix.
- `confusion_matrix.png` — baseline confusion matrix, if retained.
- `loss_curve.png` — training and validation loss.
- `training_curve_full.png` and `accuracy_curve_full.png` — additional training visualisations, if generated.
- `class_distribution.png` and `dataset_samples.png` — dataset evidence.
- `classical_cv_metrics.json`, `filter_edge_metrics.json`, and related images — classical CV evidence.
- `calibration/calibration_results.json` and `calibration/undistortion_comparison.jpg` — calibration evidence.
- `gradcam_sample.jpg` — example activation overlay.

Keep only files that exist in the final repository and are used by the report or provide useful evidence.

## 10. Git and Data Hygiene

Do not commit the full raw or processed MRI dataset unless the coursework explicitly requires it and the dataset terms permit redistribution. Provide the dataset source and preparation instructions instead.

A suitable `.gitignore` is:

```gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.env
.streamlit/secrets.toml
.DS_Store
data/raw/
data/processed/
```

Check the model file size before pushing. If the `.pth` file exceeds GitHub's regular per-file limit, use Git LFS or an approved external submission location and document how to obtain the model.

Before committing, inspect staged files:

```bash
git status
git diff --cached --stat
```

## 11. Limitations

- This compact CNN was trained on a specific public dataset. Its test performance does not establish clinical reliability or generalisation to other scanners, institutions, or patient populations.
- Meningioma has the lowest Experiment A recall and F1-score among the four classes.
- The dataset is not perfectly class-balanced.
- The keyword-based intent router is rule-based and may not understand every natural-language request.
- Camera calibration is approximate because the physical checkerboard square size was not independently measured and the RMS residual is not precision-grade.
- Grad-CAM-style overlays visualise model activations; they do not prove clinically meaningful reasoning.

## 12. References

- Brain Tumor MRI Dataset, Mendeley Data, version 1: https://data.mendeley.com/datasets/b4jzyz8wss/1
- OpenCV documentation: https://docs.opencv.org/
- PyTorch documentation: https://pytorch.org/docs/stable/
- Streamlit documentation: https://docs.streamlit.io/

---

**Project:** FCVG101 Brain MRI Visual Inspection Assistant
**Scope:** Educational computer-vision coursework prototype
**Model artifact:** `models/brain_mri_cnn_expA.pth`

# FCVG101 Brain MRI Visual Inspection Assistant

A coursework prototype for **FCVG101 – Introduction to Computer Vision**. This project combines classical image processing, a compact CNN for four-class brain MRI classification, camera calibration, and a Streamlit interface.

> **Important:** This is an educational prototype, not a medical device. Its predictions must not be used for diagnosis, screening, treatment, or clinical decisions.

## 1. Project Features

The Streamlit application provides:

- **Overview:** Image display and basic image metrics.
- **Filtering:** Box, Gaussian, and median filtering.
- **Edge Detection:** Sobel X/Y, gradient magnitude, and Canny.
- **Frequency Analysis:** FFT magnitude spectrum and low-pass filtering.
- **Feature Detection:** Harris corners and ORB/SIFT keypoints.
- **Feature Matching:** ORB/SIFT matching between two images.
- **Classification:** Four-class CNN prediction, class probabilities, and a Grad-CAM-style activation overlay.
- **Camera Calibration:** Camera intrinsics and distortion estimation from checkerboard photographs.
- **Intent Routing:** Lightweight keyword-based routing from the Overview mode.

## 2. Repository Structure

```text
FCVG101_BrainMRI_Assistant/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── app.py
│   ├── calibrate.py
│   ├── cv_pipeline.py
│   ├── intent_router.py
│   ├── prepare_dataset.py
│   └── train.py
├── tests/
│   └── test_intent_router.py
├── models/
│   └── brain_mri_cnn_expA.pth
├── data/
│   └── (local dataset; not committed)
└── outputs/
    └── (evaluation results and evidence)
```

Keep only output files that exist in the final project and are referenced by the report or useful as evidence. Do not commit duplicate ZIP archives, temporary files, virtual environments, or Python cache folders.

## 3. Dataset

**Dataset:** Brain Tumor MRI Dataset, Mendeley Data, version 1
**Source:** https://data.mendeley.com/datasets/b4jzyz8wss/1
**Original size:** 7,023 JPEG images
**Classes:** `glioma`, `meningioma`, `notumor`, `pituitary`

### Dataset Cleaning and Splitting

The preparation script:

1. Reads the official `Training` and `Testing` folders.
2. Uses MD5 hashes to identify exact duplicate files.
3. Keeps an official test copy when an exact image also occurs in training, removing the matching training copy to reduce exact-image leakage.
4. Removes redundant exact copies within each split.
5. Creates a stratified 80/20 train/validation split from the cleaned official training data using random seed 42.
6. Keeps the cleaned official test split separate.

The recorded cleaning summary reports 270 training duplicate/leakage copies and 27 duplicate test copies removed.

| Split      | Glioma | Meningioma | No tumour | Pituitary | Total |
| ---------- | -----: | ---------: | --------: | --------: | ----: |
| Train      |  1,056 |      1,064 |     1,080 |     1,152 | 4,352 |
| Validation |    265 |        267 |       270 |       288 | 1,090 |
| Test       |    299 |        304 |       381 |       300 | 1,284 |

### Expected Local Data Layout

Place the extracted dataset so that `Training` and `Testing` are directly inside `data/raw/Dataset/`:

```text
data/raw/Dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Run from the repository root:

```bash
python src/prepare_dataset.py --raw data/raw/Dataset --out data/processed --val-size 0.2 --seed 42
```

This creates:

- `data/processed/train`
- `data/processed/val`
- `data/processed/test`
- `data/processed/dataset_report.json`

The raw and processed MRI image folders are not required in GitHub. Obtain the dataset from the source above and recreate the processed folders locally.

## 4. Environment Setup

Python **3.10–3.12** is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current requirements include NumPy, OpenCV, Pillow, Matplotlib, scikit-learn, PyTorch, torchvision, and Streamlit.

If PyTorch installation fails, select a build compatible with the local operating system and hardware using the official PyTorch installation instructions.

## 5. CNN Architecture and Experiment A

The classifier is implemented in `src/train.py` and uses:

- RGB images resized to 64 × 64 pixels.
- Per-channel normalisation with mean 0.5 and standard deviation 0.5.
- Convolutional feature blocks with 8, 16, 32, and 64 channels.
- Batch normalisation, ReLU activations, and max pooling.
- Adaptive average pooling.
- Dropout and fully connected classification layers.
- Cross-entropy loss and the AdamW optimiser.
- Horizontal-flip augmentation for training images.
- Validation loss for checkpoint selection and early stopping.

### Reproduce Training

Run from the repository root after preparing the dataset:

```bash
python src/train.py --data data/processed --epochs 8 --batch-size 128 --lr 0.001 --seed 42 --subset-fraction 1.0 --output models/brain_mri_cnn_expA.pth
```

The explicit output path matches the checkpoint path loaded by `src/app.py`:

```text
models/brain_mri_cnn_expA.pth
```

The recorded Experiment A evaluation completed **7 epochs** on CPU and used the full training subset (`subset_fraction = 1.0`). The script may stop before the maximum epoch count when its early-stopping condition is met.

A new run may not reproduce identical metrics in every environment. The results below refer to the supplied Experiment A evaluation artifact.

### Experiment A Test Results

The supplied `outputs/evaluation.json` reports these results on 1,284 test images:

| Metric            |     Experiment A |
| ----------------- | ---------------: |
| Test accuracy     | **78.43%** |
| Macro precision   |           77.54% |
| Macro recall      |           78.33% |
| Macro F1-score    |           77.63% |
| Weighted F1-score |           78.05% |

Per-class results:

| Class      | Precision | Recall | F1-score | Support |
| ---------- | --------: | -----: | -------: | ------: |
| Glioma     |    76.32% | 81.94% |   79.03% |     299 |
| Meningioma |    63.77% | 55.59% |   59.40% |     304 |
| No tumour  |    89.83% | 81.10% |   85.24% |     381 |
| Pituitary  |    80.23% | 94.67% |   86.85% |     300 |

The per-class metrics, confusion matrix, dataset sizes, and training history are stored in `outputs/evaluation.json`.

The Experiment A confusion matrix is saved as:

```text
outputs/confusion_matrix_expA.png
```

### Baseline Comparison

The supplied baseline and Experiment A confusion matrices have matching test-set class supports:

- Glioma: 299
- Meningioma: 304
- No tumour: 381
- Pituitary: 300

| Measure             |    Baseline |  Experiment A |
| ------------------- | ----------: | ------------: |
| Correct predictions | 936 / 1,284 | 1,007 / 1,284 |
| Test accuracy       |      72.90% |        78.43% |

Experiment A improves accuracy by **5.53 percentage points**, corresponding to 71 additional correct predictions.

The largest recall improvement is for glioma. Meningioma remains the most challenging class, while no-tumour recall is lower than in the baseline matrix. Overall accuracy should therefore be interpreted alongside per-class metrics.

The baseline and Experiment A are treated as a comparison on the same test dataset in this project. Matching class supports alone do not establish that every individual test image is identical; retain the same split files or split provenance when reproducing the comparison.

## 6. Run the Streamlit Application

Run from the repository root:

```bash
streamlit run src/app.py
```

The application loads the model from:

```text
models/brain_mri_cnn_expA.pth
```

Upload an image and choose a task mode. Feature matching requires a second image; camera calibration requires multiple checkerboard photographs.

The upload controls list common image extensions. HEIC/HEIF decoding is not guaranteed by the current requirements file because a HEIF plugin is not included. Use JPEG or PNG for the most reliable workflow.

## 7. Camera Calibration

The recorded experiment used ten checkerboard photographs.

| Parameter                |                   Value |
| ------------------------ | ----------------------: |
| Inner-corner pattern     |                  6 × 9 |
| Assumed square size      |                   20 mm |
| Working image resolution |     1071 × 1428 pixels |
| Images used              |                      10 |
| RMS reprojection error   | **2.4736 pixels** |

The estimated camera matrix and distortion coefficients are stored in:

```text
outputs/calibration/calibration_results.json
```

The script orientation-normalises images and resizes them to a common working resolution. Focal lengths are therefore in working-resolution pixels, not native sensor pixels.

The 20 mm square size was assumed from the project checkerboard specification and was not independently measured. The RMS residual indicates an approximate calibration result, not precision-grade metrology.

This experiment demonstrates calibration of the camera used to photograph the checkerboard; it does not calibrate an MRI scanner.

### Reproduce Calibration

Place checkerboard photographs in `data/calibration/` and run:

```bash
python src/calibrate.py --images data/calibration --output outputs/calibration
```

The script defaults to 6 × 9 inner corners and 20 mm squares. Change these only if the physical checkerboard differs.

## 8. Tests

The repository includes `tests/test_intent_router.py` for the keyword-based intent-routing logic.

Run from the repository root:

```bash
python -m pytest tests/
```

Only report tests as passed after executing them in the target environment.

## 9. Output and Evidence Files

The `outputs/` directory may include:

- `evaluation.json` — Experiment A metrics, confusion matrix, training history, and dataset sizes.
- `confusion_matrix_expA.png` — Experiment A test confusion matrix.
- `confusion_matrix.png` — baseline confusion matrix, if retained.
- `loss_curve.png` — training and validation loss.
- `training_curve_full.png` and `accuracy_curve_full.png` — additional training visualisations, if generated.
- `class_distribution.png` and `dataset_samples.png` — dataset evidence.
- `classical_cv_metrics.json`, `filter_edge_metrics.json`, and related images — classical CV evidence.
- `calibration/calibration_results.json` and `calibration/undistortion_comparison.jpg` — calibration evidence.
- `gradcam_sample.jpg` — example activation overlay.

Keep only files that exist in the final repository and are used by the report or provide useful evidence.

## 10. Git and Data Hygiene

Do not commit the full raw or processed MRI dataset unless the coursework explicitly requires it and the dataset terms permit redistribution. Provide the dataset source and preparation instructions instead.

A suitable `.gitignore` is:

```gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.env
.streamlit/secrets.toml
.DS_Store
data/raw/
data/processed/
```

Check the model file size before pushing. If the `.pth` file exceeds GitHub's regular per-file limit, use Git LFS or an approved external submission location and document how to obtain the model.

Before committing, inspect staged files:

```bash
git status
git diff --cached --stat
```

## 11. Limitations

- This compact CNN was trained on a specific public dataset. Its test performance does not establish clinical reliability or generalisation to other scanners, institutions, or patient populations.
- Meningioma has the lowest Experiment A recall and F1-score among the four classes.
- The dataset is not perfectly class-balanced.
- The keyword-based intent router is rule-based and may not understand every natural-language request.
- Camera calibration is approximate because the physical checkerboard square size was not independently measured and the RMS residual is not precision-grade.
- Grad-CAM-style overlays visualise model activations; they do not prove clinically meaningful reasoning.

## 12. References

- Brain Tumor MRI Dataset, Mendeley Data, version 1: https://data.mendeley.com/datasets/b4jzyz8wss/1
- OpenCV documentation: https://docs.opencv.org/
- PyTorch documentation: https://pytorch.org/docs/stable/
- Streamlit documentation: https://docs.streamlit.io/

---

**Project:** FCVG101 Brain MRI Visual Inspection Assistant
**Scope:** Educational computer-vision coursework prototype
**Model artifact:** `models/brain_mri_cnn_expA.pth`
