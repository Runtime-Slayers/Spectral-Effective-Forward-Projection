# Spectral-Effective Forward Projection (SE-FP)

Official PyTorch implementation of **Spectral-Effective Forward Projection (SE-FP)**: a modality-agnostic, backpropagation-free learning framework combining sample-grouped cross-validation, a fixed 4th-order Sobolev–Biharmonic spectral filter, and an unsupervised ZCA-whitened patchbank inside an inner-CV simplex multiple-kernel learning (MKL) head.

## Architecture Overview

Every 1D signal `(N, L, C_in)` or 2D image `(N, H, W, C_in)` passes through three feedback-free branches:

1. **Branch 1 — SE-FP Core (`cGCV` + `HO-AFC` / low-shot `EB-AFC`)**
   Single-pass QR-orthogonalised `tanh` Forward Projection with a Gauss–Newton sample-grouped cluster-risk surrogate (`cGCV`) for patch-unfolded convolutional layers, dual LOOCV ridge when `N < m`, and adaptive feature-conditioning selection: defaults to stratified 80/20 holdout `AUC+Acc` (`HO-AFC`, fallback `raw` if `N_val < 20`) on full-scale folds, while retaining continuous LOOCV-MSE (`EB-AFC`) for low-shot regimes (`N_c <= 50`) where preserving 100% of samples matters.
2. **Branch 2 — Gated Sobolev–Biharmonic Spectral Filter (`K_SB`)**
   Non-learned 4th-order spectral multiplier `G_SB(w; l1, l2) = (1 + l1^2 ||w||^2 + l2^4 ||w||^4)^(-1)` paired with per-channel MAD high-frequency soft-shrinkage (Parseval `L^2` contraction `<= 1`), train-only LOOCV lengthscale selection, and an RBF / Nyström readout.
3. **Branch 3 — Unsupervised ZCA Patchbank (`K_ZCA`)**
   Label-free contrast-normalised, ZCA-whitened local 1D/2D patches encoded against `K_dict = 192` energy-sampled dictionary atoms with polarity-split ReLU activations (`tau = 0.25`) and spatial pooling.
4. **Inner-CV Simplex MKL Fusion**
   Out-of-fold (`K_stack = min(3, n_min)`) `L2`-stabilised Brier simplex weighting via SLSQP combining RMS-scaled branch logits.

## Repository Structure

```text
Spectral-Effective-Forward-Projection/
├── run_sefp.py                  # Main 12-dataset benchmark (Stages A–D, 10-fold float32)
├── run_sefp_extended.py         # Extended validation: inductive s_k^tr, 2x2 factorial,
│                                #   cGCV-2 / Woodbury LOSO, ZCA peers, full-50k CIFAR10
├── src/
│   └── sefp_core/
│       ├── __init__.py
│       ├── core.py              # Conditioners, QR-orthogonal targets, ridge solvers, metrics
│       ├── data.py              # Dataset loaders & deterministic stratified subsampling
│       ├── models.py            # MLP, 1D-CNN, 2D-CNN, and ViT Forward Projection backbones
│       └── baselines.py         # Matched-backbone BP and local-supervision baselines
├── requirements.txt
├── LICENSE
└── .gitignore
```

> **Note:** This repository contains **code only** (no manuscript files, PDFs, or pre-bundled dataset archives).

## Installation

```bash
git clone https://github.com/Runtime-Slayers/Spectral-Effective-Forward-Projection.git
cd Spectral-Effective-Forward-Projection
pip install -r requirements.txt
```

## Datasets

Place the `.npz` benchmark archives in a local directory and point `SEFP_DATA_DIR` (or `SEFP_INPUT_ROOT` for recursive discovery) to it:

- `FashionMNIST_data.npz`, `human_nontata_promoters_data.npz`, `ptbxl_mi_data.npz`, `CIFAR10_data.npz`, `cxr_data.npz`, `oct_data.npz` — Mendeley Data: https://data.mendeley.com/datasets/fb7xddyxs4/2
- `ECG5000_data.npz` — UCR Time Series Archive
- `bloodmnist_data.npz`, `breastmnist_data.npz`, `organamnist_data.npz`, `pneumoniamnist_data.npz` — MedMNIST v2

## Reproduction

### 1. Main Benchmark Suite (Stages A–D)

Runs the 12-dataset 10-fold attribution ladder, gradient-free peers (`K-ELM`, `BLS`, `edRVFL`, `Scattering+Ridge`), matched-backbone `BP`, `ResNet-18`/`InceptionTime`, 5-draw disjoint few-shot sweeps, and Stage D theoretical verification:

```bash
export SEFP_DATA_DIR=/path/to/npz_archives
export SEFP_OUT_DIR=./outputs/sefp_results
python run_sefp.py
```

### 2. Extended Validation Suite

Runs 5-seed Stage D (`i.i.d. GCV`, `cGCV-1`, `cGCV-2`, exact Woodbury LOSO), strictly inductive train/OOF RMS logit scaling (`s_k^tr`), isolated per-branch peak CUDA VRAM, pure `2×2` factorial (`cGCV × EB-AFC`), matched-front-end `ZCA` peers, 2nd-order 2D Gabor scattering, uniformly tuned `BP (Matched)`, full-50k `CIFAR10` (3-fold `40k/10k`), and inductive few-shot verification:

```bash
export SEFP_DATA_DIR=/path/to/npz_archives
export SEFP_EXT_OUT_DIR=./outputs/sefp_extended_results
python run_sefp_extended.py
```

### Quick Smoke Test

```bash
SEFP_DRY_RUN=1 SEFP_DATA_DIR=/path/to/npz_archives python run_sefp.py
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SEFP_DATA_DIR` / `SEFP_INPUT_ROOT` | `/kaggle/input` | Root directory searched for `*_data.npz` archives |
| `SEFP_OUT_DIR` | `/kaggle/working/sefp_q1_results` | Output directory for `run_sefp.py` |
| `SEFP_EXT_OUT_DIR` | `/kaggle/working/sefp_extended_results` | Output directory for `run_sefp_extended.py` |
| `SEFP_N_FOLDS` | `10` | Number of stratified outer folds |
| `SEFP_FS_REPS` | `5` | Number of disjoint few-shot draws per `(dataset, N_c)` |
| `SEFP_AFC_MODE` | `holdout` | Full-scale Branch 1 AFC selector (`holdout` = `HO-AFC`, `ebafc` = `EB-AFC`) |
| `SEFP_DRY_RUN` | `0` | Set to `1` for a 1-fold, 1-draw, 2-epoch smoke test |

## Hardware Note

All benchmark runs use `float32` tensors (with `float64` eigendecompositions inside `cGCV`/LOOCV/ZCA solves) and checkpoint immediately after every completed dataset to allow safe resumption.

## Authors

- **Boddu Saran** — Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
- **Varshita Killampalli** — Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
- **Sevita Vasantula** — Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
- **Likith Palakurthi** — Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore

## License

Released under the [MIT License](LICENSE).
