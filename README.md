# Ultrasound Lesion Localization and Clinical Risk Prediction for AI-Assisted Endometriosis Decision Support

Code for the research paper of the same name. It contains two Jupyter notebooks and one figure script:

| Step | File | What it does |
|---|---|---|
| 1 | `notebooks/01_clinical_risk_model.ipynb` | Trains logistic regression, random forest and a multilayer perceptron on the public clinical dataset; bootstrap confidence intervals; evaluation with CA-125 and CRP missing; interactive risk calculator |
| 2 | `notebooks/02_ultrasound_unet.ipynb` | Trains a U-Net on the ultrasound dataset with an image-level split and a patient-level split; Dice/IoU; Figures 5 and 6; interactive lesion analysis tool |
| 3 | `scripts/make_clinical_figures.py` | Figures 2–4 of the paper (ROC curves, feature importance and CA-125 values, label-formula check) |

**This is a research prototype. It is not clinically validated and is not intended for diagnosis.**

## Data (not included in this repository)

Both datasets are public. They are downloaded from their original sources, not copied here.

- **Clinical dataset** (5,000 records, 14 variables): https://github.com/DeepetSharma/Endometriosis-dataset
  Notebook 1 and the figure script read `endometriosis_data.csv` directly from that repository.
- **Ultrasound dataset**, version 1 (711 image–mask pairs from 173 patients):
  Liu et al., *Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions*, figshare, 2026.
  https://doi.org/10.6084/m9.figshare.31927908.v1
  Download `GZUCMEMsdata.zip` and place it in the same folder as Notebook 2. (A later version 2 contains 781 images from 218 patients; the paper used version 1.)

No patient data, model weights, API keys or personal file paths are stored in this repository.

## Setup

Python 3.13 was used for testing. Install the pinned packages:

```
pip install -r requirements.txt
```

The notebooks were originally run on Google Colab with a GPU. They also run on a CPU (Notebook 2 is slow on a CPU).

## Run order

1. `notebooks/01_clinical_risk_model.ipynb`: run all cells top to bottom.
2. `notebooks/02_ultrasound_unet.ipynb`: put `GZUCMEMsdata.zip` next to the notebook, then run all cells top to bottom. The patient-level cell retrains the U-Net from scratch; the Figures 5 and 6 cell must run after it. The last cell (interactive tool) needs your own image saved as `my_ultrasound.jpg`.
3. `scripts/make_clinical_figures.py`: `python scripts/make_clinical_figures.py`. It reads the clinical dataset from its original GitHub repository and saves Figures 2–4 to `figs/`. It also prints the label-formula weights.

## Random seeds

| Where | Seed |
|---|---|
| Notebook 1: train/validation/test split, NumPy, PyTorch, random forest | `SEED = 11` |
| Notebook 2: image-level train/validation/test split | `random_state=42` |
| Notebook 2: patient-level split (`GroupShuffleSplit`) | `random_state=42` |
| Notebook 2: patient-level U-Net initialization | `torch.manual_seed(42)` |
| Notebook 2: image-level U-Net initialization | not seeded in the reported run |
| Figure script | `random_state=11` (same split as Notebook 1) |

## Reproducibility notes

- Logistic regression and random forest results in Notebook 1 reproduce exactly (AUC 0.9999 and 0.984; AUC 0.739 with CA-125 and CRP missing).
- The multilayer perceptron gives slightly different numbers on CPU than on a GPU (for example, accuracy 0.976 on CPU versus 0.969 reported).
- The image-level split depends on the order in which the operating system lists the image files. On Google Colab, 96 of the 107 image-level test images came from patients who also had images in training; on another machine the same code gave 97 of 107. To make the split identical everywhere, wrap the `ROOT.rglob(...)` calls in `sorted(...)` (this changes which images land in each set, so results will differ slightly from the paper).
- U-Net training on a GPU is not fully deterministic, and the image-level model was not seeded, so Dice and IoU vary between runs. The reported run gave a mean Dice of 0.643 for both splits.
