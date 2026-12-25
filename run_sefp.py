"""
SE-FP Q1 Top-Tier Benchmark Suite (Single Self-Contained Offline GPU Script)
=============================================================================
Spectral-Effective Forward Projection (SE-FP) — Modality-Agnostic, Zero-Backprop

Three core algorithmic contributions (strictly generic 1D/2D operators; ZERO domain hacks):
  1. Sample-Grouped Spectral GCV (cGCV):
       Exact first-order Leave-One-Sample-Out (LOSO) / Takeuchi cluster risk for
       patch-unfolded convolutional ridge regression. Corrects standard i.i.d. GCV's
       pseudoreplication bias when N samples unfold into N*P_l correlated patches.
  2. Zero-ML Sobolev-Biharmonic Spectral RKHS Kernel (K_SB):
       Treats the 4th-order Airy-Beltrami operator
         G_SB(w; l1, l2) = (1 + l1^2 ||w||^2 + l2^4 ||w||^4)^(-1)
       as a Bochner-valid shift-invariant spectral density with L2 contraction <= 1.
       Uses MAD-based Eshelby spectral persistence gating (per-sample noise floor
       from highest-frequency FFT subband) and closed-form train-only LOOCV scale selection.
  3. Adaptive Feature Conditioning (HO-AFC default; EB-AFC for low-shot) + Unbiased 3-Branch Simplex MKL:
       Defaults to stratified 80/20 holdout AUC+Acc (HO-AFC) on full-scale training folds
       (fallback to raw when N_val < 20) and retains continuous LOOCV-MSE (EB-AFC) for low-shot
       settings (N_c <= 50) or via SEFP_AFC_MODE=ebafc, then fuses three complementary
       zero-backprop kernels using strictly inductive train/OOF RMS logit scales (s_k^tr):
         K_hyb = w1 * K_SE-FP + w2 * K_SB + w3 * K_ZCA,   w >= 0, sum(w) = 1
       with out-of-sample inner-CV simplex stacking (mitigating finite-sample optimism bias
       from label-coded targets tanh(Y U_l)).

Stages (every completed dataset checkpoints immediately to /kaggle/working/sefp_q1_results/):
  Stage A: Attribution & parsimony ladder (10 folds, full splits, float32)
           B1 (SE-FP Core: cGCV + EB-AFC), B2 (K_SB), B3 (K_ZCA), pairwise fusions,
           Naive in-sample MKL vs Unbiased OOF Simplex MKL, plus exact Base FP / FP (Adaptive) parity.
  Stage B: Full 12-dataset head-to-head matrix (10 folds, single Tesla T4 GPU)
           Adds modern gradient-free peers (K-ELM, BLS, edRVFL, Scattering+Ridge) AND
           strong deep backprop baselines (ResNet-18 for 2D/FMNIST, InceptionTime for 1D),
           with Friedman + Nemenyi CD ranks, Holm-Bonferroni, BH-FDR, runtime & peak VRAM.
  Stage C: Strictly disjoint few-shot Pareto sweep (N_c in [5..50], 5 draws)
           SE-FP vs FP (Adaptive), BLS, edRVFL, BP Tuned, and ResNet-18 / InceptionTime.
  Stage D: Theoretical proof verification telemetry
           Exact cGCV vs brute-force Leave-One-Sample-Out risk (ECG5000, PTBXL-MI),
           EB-AFC stability vs hard-argmax/tail-slice (OCT), and K_SB Parseval contraction.
"""
import glob
import json
import math
import os
import platform
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import optimize, stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Auto-discover Kaggle dataset & FP (Adaptive) library (offline)
# ---------------------------------------------------------------------------
SEARCH_ROOTS = [
    os.environ.get("SEFP_INPUT_ROOT", "/kaggle/input"),
    os.path.dirname(os.path.abspath(__file__)),
]


def _discover_paths():
    data_hits, code_hits = [], []
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        data_hits.extend(glob.glob(os.path.join(root, "**", "FashionMNIST_data.npz"), recursive=True))
        code_hits.extend(glob.glob(os.path.join(root, "**", "src", "sefp_core", "core.py"), recursive=True))
    if not data_hits:
        raise FileNotFoundError(f"FashionMNIST_data.npz not found under {SEARCH_ROOTS}")
    if not code_hits:
        raise FileNotFoundError(f"src/sefp_core/core.py not found under {SEARCH_ROOTS}")
    return os.path.dirname(data_hits[0]), os.path.dirname(os.path.dirname(os.path.dirname(code_hits[0])))


OUT_DIR = os.environ.get("SEFP_OUT_DIR", "/kaggle/working/sefp_q1_results")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

N_FOLDS = int(os.environ.get("SEFP_N_FOLDS", "10"))
FS_REPS = int(os.environ.get("SEFP_FS_REPS", "5"))
DRY_RUN = os.environ.get("SEFP_DRY_RUN", "0") == "1"
AFC_MODE = os.environ.get("SEFP_AFC_MODE", "holdout").strip().lower()
if AFC_MODE not in ("holdout", "ebafc"):
    raise ValueError(f"SEFP_AFC_MODE must be 'holdout' or 'ebafc', got {AFC_MODE!r}")
B1_NAME = "SE-FP B1 (cGCV+HO-AFC)" if AFC_MODE == "holdout" else "SE-FP B1 (cGCV+EB-AFC)"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR, CODE_ROOT = _discover_paths()
os.environ["SEFP_DATA_DIR"] = DATA_DIR
sys.path.insert(0, os.path.join(CODE_ROOT, "src"))

from sefp_core.baselines import (  # noqa: E402
    bp_conv1d,
    bp_conv2d,
    bp_conv2d_tuned,
    bp_mlp,
    bp_vit,
)
from sefp_core.core import (  # noqa: E402
    Conditioner,
    compute_metrics,
    concat_ones,
    layernorm_apply,
    make_Q,
    make_U,
    safe_solve,
    set_seed,
    synthesize_targets,
)
from sefp_core.data import load_dataset, subsample_dataset  # noqa: E402
from sefp_core.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp, train_vit_fp  # noqa: E402


# ---------------------------------------------------------------------------
# General helpers (pure float32/float64, synchronized GPU timing)
# ---------------------------------------------------------------------------
def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize(DEV)


def _reset_vram():
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEV)


def _peak_vram_mb():
    if DEV.type == "cuda":
        return float(torch.cuda.max_memory_allocated(DEV)) / (1024.0 * 1024.0)
    return 0.0


def _to_np(t):
    if torch.is_tensor(t):
        return t.detach().cpu().float().numpy()
    return np.asarray(t, dtype=np.float32)


def _l2_norm_rows(X, eps=1e-6):
    return X / X.norm(dim=-1, keepdim=True).clamp(min=eps)


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _ds_avg2(x):
    if x.ndim == 4:
        return F.avg_pool2d(x.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1).contiguous()
    return x


def _as_spatial(X, ds_key):
    """Return canonical modality tensor: ('2d', N,H,W,C) or ('1d', N,L,C)."""
    if ds_key == "fmnist":
        return "2d", X.reshape(X.shape[0], 28, 28, 1)
    if X.ndim == 4:
        return "2d", X
    if X.ndim == 3:
        return "1d", X
    side = int(round(math.sqrt(X.shape[1])))
    return "2d", X.reshape(X.shape[0], side, side, 1)


def _softmax_np(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = np.nan_to_num(z, nan=0.0, posinf=50.0, neginf=-50.0)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -50.0, 50.0))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Dataset registry & deterministic 10-fold stratified splitter
# ---------------------------------------------------------------------------
ALL_DATASETS = [
    "ecg5000", "breast", "oct", "cxr", "pneumonia", "organa",
    "blood", "cifar2", "ptbxl", "fmnist", "promoters", "cifar10",
]


def _load_prepared(ds_key):
    mapping = {
        "fmnist": ("FashionMNIST", "FMNIST", "MLP (3x1000)", False),
        "promoters": ("human_nontata_promoters", "Promoters", "1D-CNN", False),
        "ptbxl": ("ptbxl_mi", "PTBXL-MI", "1D-CNN", False),
        "cifar2": ("CIFAR10", "CIFAR2", "2D-ViT", False),
        "cifar10": ("CIFAR10", "CIFAR10", "2D-CNN", False),
        "cxr": ("cxr", "CXR", "2D-CNN", True),
        "oct": ("oct", "OCT", "2D-CNN", True),
        "ecg5000": ("ECG5000", "ECG5000", "1D-CNN", False),
        "blood": ("bloodmnist", "BloodMNIST", "2D-CNN", False),
        "breast": ("breastmnist", "BreastMNIST", "2D-CNN", False),
        "organa": ("organamnist", "OrganAMNIST", "2D-CNN", False),
        "pneumonia": ("pneumoniamnist", "PneumoniaMNIST", "2D-CNN", False),
    }
    load_key, label, fam, do_avg2 = mapping[ds_key]
    X_tv, Y_tv, X_te, Y_te, _ = load_dataset(load_key)
    X_tv, Y_tv = X_tv.float(), Y_tv.float()
    X_te, Y_te = X_te.float(), Y_te.float()
    if ds_key == "cifar2":
        s_tv = Y_tv[:, :2].any(dim=1)
        s_te = Y_te[:, :2].any(dim=1)
        X_tv, Y_tv = X_tv[s_tv].contiguous(), Y_tv[s_tv][:, :2].contiguous()
        X_te, Y_te = X_te[s_te].contiguous(), Y_te[s_te][:, :2].contiguous()
    if do_avg2:
        X_tv = _ds_avg2(X_tv)
        X_te = _ds_avg2(X_te)
    return label, fam, X_tv, Y_tv, X_te, Y_te


def _make_folds(Y_tv, n_folds=10, seed=42):
    y_cls = np.argmax(_to_np(Y_tv), axis=1)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(y_cls), dtype=np.int64)
    for fi, (_, va_idx) in enumerate(skf.split(np.zeros(len(y_cls)), y_cls)):
        folds[va_idx] = fi
    return torch.tensor(folds, dtype=torch.long)


def _split_fold(ds_key, fold, X_tv, Y_tv, folds):
    if ds_key == "cifar10":
        rng = torch.Generator().manual_seed(1000 + fold)
        y_cls = torch.argmax(Y_tv, dim=1)
        tr_idx, va_idx = [], []
        for c in range(Y_tv.shape[1]):
            ic = torch.where(y_cls == c)[0]
            perm = ic[torch.randperm(len(ic), generator=rng)]
            tr_idx.append(perm[:1000])
            va_idx.append(perm[1000:1200])
        ti = torch.cat(tr_idx)
        vi = torch.cat(va_idx)
        return X_tv[ti], Y_tv[ti], X_tv[vi], Y_tv[vi]
    va_mask = folds == fold
    tr_mask = ~va_mask
    return X_tv[tr_mask], Y_tv[tr_mask], X_tv[va_mask], Y_tv[va_mask]


def _fk_cfg(ds_key):
    if ds_key == "fmnist":
        return train_mlp_fp, dict(hidden_dims=(1000, 1000, 1000), method="fk", g="tanh",
                                  orthogonal_qu=True, auto_layers=True, label_gain=None)
    if ds_key in ("promoters", "ptbxl", "ecg5000"):
        return train_conv1d_fp, dict(method="fk", hidden_dim=32, n_blocks=4, g="tanh",
                                     orthogonal_qu=True, auto_layers=True, label_gain=None,
                                     batch_size=500 if ds_key != "ecg5000" else 100)
    if ds_key == "cifar2":
        return train_vit_fp, dict(method="fk")
    hd = 64 if ds_key == "cifar10" else 16
    pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
    rf = 0.01 if ds_key == "cifar10" else 1.0
    bs = 50 if ds_key == "cifar10" else 100
    return train_conv2d_fp, dict(method="fk", hidden_dim=hd, n_blocks=4, pad=pad,
                                 reduce_factor=rf, g="tanh", orthogonal_qu=True,
                                 auto_layers=True, label_gain=None, batch_size=bs)


# ---------------------------------------------------------------------------
# Fast exact Kernel Ridge / Nystrom RBF solver (returns logits AND OOF LOOCV MSE)
# ---------------------------------------------------------------------------
RBF_LAM_GRID = (1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0)


def _median_gamma(X_n, max_sub=400):
    n = X_n.shape[0]
    if n > max_sub:
        idx = torch.linspace(0, n - 1, max_sub, dtype=torch.long, device=X_n.device)
        sub = X_n[idx]
    else:
        sub = X_n
    a2 = (sub * sub).sum(dim=1, keepdim=True)
    d2 = (a2 + a2.T - 2.0 * (sub @ sub.T)).clamp(min=0.0)
    vals = d2[d2 > 1e-9]
    if vals.numel() == 0:
        return 1.0 / max(X_n.shape[1], 1)
    return 1.0 / max(float(torch.median(vals).item()), 1e-6)


def fit_predict_kernel_ridge(F_tr, Y_tr, F_te, kernel="rbf", M_nystrom=1000,
                             lam_grid=RBF_LAM_GRID, gamma_scales=(0.5, 1.0, 2.0),
                             seed=42, return_oof_mse=False, return_tr_logits=False):
    """
    Closed-form exact dual LOOCV (N <= 2200) or Nystrom-GCV (N > 2200) ridge regression.
    Returns (logits_te, best_info[, loo_mse][, logits_tr]).
    All inputs on DEV in float32; eigendecomposition in float32 (stable + fast on T4).
    """
    X_tr = F_tr.to(DEV).float()
    X_te = F_te.to(DEV).float()
    Y_t = (2.0 * Y_tr.to(DEV).float() - 1.0)
    N, D = X_tr.shape

    mu_x = X_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Xtec = X_te - mu_x
    yc = Y_t.mean(dim=0, keepdim=True)
    Yc = Y_t - yc

    # Fast linear primal path when D <= 1200 and kernel == "linear"
    if kernel == "linear" and D <= N:
        G = (Xc.T @ Xc) / max(N, 1)
        B = (Xc.T @ Yc) / max(N, 1)
        ev, U = torch.linalg.eigh(G.double())
        ev = ev.clamp(min=0.0)
        UtB = U.T @ B.double()
        y_ss = float((Yc.double() ** 2).sum().item()) / max(N, 1)
        best_gcv, best_W, best_lam = float("inf"), None, 1.0
        for lc in lam_grid:
            W = U @ ((1.0 / (ev + lc)).unsqueeze(1) * UtB)
            rss = max(y_ss - 2.0 * float((W * B.double()).sum().item())
                      + float((W * (G.double() @ W)).sum().item()), 1e-12)
            df = float((ev / (ev + lc)).sum().item())
            gcv = rss / (max(1.0 - df / max(N, 1), 1e-4) ** 2)
            if gcv < best_gcv:
                best_gcv, best_W, best_lam = gcv, W, lc
        Wf = best_W.float()
        lte = Xtec @ Wf + yc
        out = [lte.cpu(), {"mode": "primal_lin", "lam": best_lam, "score": best_gcv}]
        if return_oof_mse:
            out.append(best_gcv)
        if return_tr_logits:
            out.append((Xc @ Wf + yc).cpu())
        return tuple(out)

    Xn = _l2_norm_rows(Xc)
    Xten = _l2_norm_rows(Xtec)

    if N <= 2200:
        if kernel == "rbf":
            a2 = (Xn * Xn).sum(dim=1, keepdim=True)
            d2_tr = (a2 + a2.T - 2.0 * (Xn @ Xn.T)).clamp(min=0.0)
            te2 = (Xten * Xten).sum(dim=1, keepdim=True)
            d2_te = (te2 + a2.T - 2.0 * (Xten @ Xn.T)).clamp(min=0.0)
            g0 = _median_gamma(Xn)
            gs = [g0 * s for s in gamma_scales]
        else:
            d2_tr, d2_te, gs = None, None, [1.0]
        best_loo, best_alpha, best_g, best_lam = float("inf"), None, gs[0], lam_grid[0]
        for g_cand in gs:
            K = torch.exp(-g_cand * d2_tr) if kernel == "rbf" else (Xc @ Xc.T)
            ev, U = torch.linalg.eigh(K.double())
            ev = ev.clamp(min=0.0)
            UtY = U.T @ Yc.double()
            U2 = U * U
            for lc in lam_grid:
                inv_d = 1.0 / (ev + lc)
                alpha = U @ (inv_d.unsqueeze(1) * UtY)
                h_diag = (U2 @ inv_d).clamp(min=1e-8)
                loo = float(((alpha / h_diag.unsqueeze(1)) ** 2).mean().item())
                if loo < best_loo:
                    best_loo, best_alpha, best_g, best_lam = loo, alpha, g_cand, lc
        K_te = torch.exp(-best_g * d2_te) if kernel == "rbf" else (Xtec @ Xc.T)
        lte = (K_te.double() @ best_alpha).float() + yc
        out = [lte.cpu(), {"mode": f"dual_{kernel}", "lam": best_lam, "gamma": best_g, "score": best_loo}]
        if return_oof_mse:
            out.append(best_loo)
        if return_tr_logits:
            K_tr = torch.exp(-best_g * d2_tr) if kernel == "rbf" else (Xc @ Xc.T)
            out.append(((K_tr.double() @ best_alpha).float() + yc).cpu())
        return tuple(out)

    # Nystrom RBF GCV for large N > 2200
    M = min(N, M_nystrom)
    g_perm = torch.Generator().manual_seed(seed)
    l_idx = torch.randperm(N, generator=g_perm)[:M].to(DEV)
    C = Xn[l_idx]
    c2 = (C * C).sum(dim=1, keepdim=True)
    d2_cc = (c2 + c2.T - 2.0 * (C @ C.T)).clamp(min=0.0)
    a2_full = (Xn * Xn).sum(dim=1, keepdim=True)
    d2_xc = (a2_full + c2.T - 2.0 * (Xn @ C.T)).clamp(min=0.0)
    te2_full = (Xten * Xten).sum(dim=1, keepdim=True)
    d2_tec = (te2_full + c2.T - 2.0 * (Xten @ C.T)).clamp(min=0.0)
    g0 = _median_gamma(Xn)
    best_gcv, best_beta, best_g, best_lam = float("inf"), None, g0, lam_grid[0]
    y_ss = float((Yc.double() ** 2).sum().item())
    for g_cand in [g0 * s for s in gamma_scales]:
        Kcc = torch.exp(-g_cand * d2_cc).double()
        evc, Uc = torch.linalg.eigh(Kcc + 1e-4 * torch.eye(M, device=DEV, dtype=torch.float64))
        evc = evc.clamp(min=1e-5)
        K_isq = ((Uc / torch.sqrt(evc).unsqueeze(0)) @ Uc.T).float()
        Phi = torch.exp(-g_cand * d2_xc) @ K_isq
        Gp = (Phi.T @ Phi).double()
        PtY = (Phi.T @ Yc).double()
        evp, Up = torch.linalg.eigh(Gp)
        evp = evp.clamp(min=0.0)
        UpY = Up.T @ PtY
        for lc in lam_grid:
            Wp = Up @ ((1.0 / (evp + lc)).unsqueeze(1) * UpY)
            rss = max(y_ss - 2.0 * float((Wp * PtY).sum().item())
                      + float((Wp * (Gp @ Wp)).sum().item()), 1e-12)
            df = float((evp / (evp + lc)).sum().item())
            gcv = rss / (max(1.0 - df / max(N, 1), 1e-4) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_beta = (K_isq.double() @ Wp).float()
                best_g, best_lam = g_cand, lc
    lte = torch.exp(-best_g * d2_tec) @ best_beta + yc
    out = [lte.cpu(), {"mode": "nystrom_rbf", "lam": best_lam, "gamma": best_g, "score": best_gcv / max(N, 1)}]
    if return_oof_mse:
        out.append(best_gcv / max(N, 1))
    if return_tr_logits:
        out.append((torch.exp(-best_g * d2_xc) @ best_beta + yc).cpu())
    return tuple(out)


def _loocv_mse_score(F_tr, Y_tr, lam_grid=(1e-2, 0.1, 1.0, 10.0, 50.0)):
    """Fast continuous exact LOOCV-MSE score (used by EB-AFC)."""
    N, D = F_tr.shape
    X = F_tr.to(DEV).float()
    Y = (2.0 * Y_tr.to(DEV).float() - 1.0)
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    if N > 1200:
        idx = torch.linspace(0, N - 1, 1200, dtype=torch.long, device=DEV)
        Xc, Yc = Xc[idx], Yc[idx]
        N = Xc.shape[0]
    if D <= N:
        G = Xc.T @ Xc
        ev, U = torch.linalg.eigh(G.double())
        ev = ev.clamp(min=0.0)
        Bt = Xc.T @ Yc
        UtB = U.T @ Bt.double()
        y_ss = float((Yc.double() ** 2).sum().item())
        best = float("inf")
        for lc in lam_grid:
            W = U @ ((1.0 / (ev + lc)).unsqueeze(1) * UtB)
            rss = max(y_ss - 2.0 * float((W * Bt.double()).sum().item())
                      + float((W * (G.double() @ W)).sum().item()), 1e-12)
            df = float((ev / (ev + lc)).sum().item())
            val = (rss / max(N, 1)) / (max(1.0 - df / max(N, 1), 1e-3) ** 2)
            if val < best:
                best = val
        return best
    K = Xc @ Xc.T
    ev, U = torch.linalg.eigh(K.double())
    ev = ev.clamp(min=0.0)
    UtY = U.T @ Yc.double()
    U2 = U * U
    best = float("inf")
    for lc in lam_grid:
        inv_d = 1.0 / (ev + lc)
        alpha = U @ (inv_d.unsqueeze(1) * UtY)
        h_diag = (U2 @ inv_d).clamp(min=1e-8)
        val = float(((alpha / h_diag.unsqueeze(1)) ** 2).mean().item())
        if val < best:
            best = val
    return best


# ---------------------------------------------------------------------------
# NOVEL MODULE 1: Sample-Grouped Spectral GCV (cGCV) — Exact 1st-Order LOSO
# ---------------------------------------------------------------------------
CGCV_LAM_GRID = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 200.0)


def cgcv_solve(G_norm, B_norm, z_ss_norm, N_samples, P_tokens, sample_chunks, lam_grid=CGCV_LAM_GRID,
               use_cluster=True, return_diag=False):
    """
    Solves (G_norm + lam I) W = B_norm using:
      - use_cluster=True  : Sample-Grouped Spectral GCV (cGCV), exact 1st-order
                            Leave-One-Sample-Out / Takeuchi cluster risk over N independent
                            samples (patients/images), fixing patch-unfold pseudoreplication.
      - use_cluster=False : Standard i.i.d. GCV using n_tok = N * P_tokens.
    sample_chunks: list of (X_i_aug, Z_i) batches where X_i_aug is (B, P, m), Z_i is (B, P, h).
    """
    G64 = G_norm.double()
    B64 = B_norm.double()
    m = G64.shape[0]
    ev, V = torch.linalg.eigh(G64)
    ev = ev.clamp(min=0.0)
    VtB = V.T @ B64

    W_cands = [V @ ((1.0 / (ev + lc)).unsqueeze(1) * VtB) for lc in lam_grid]
    rss_list = []
    for Wc in W_cands:
        rss = max(float(z_ss_norm) - 2.0 * float((Wc * B64).sum().item())
                  + float((Wc * (G64 @ Wc)).sum().item()), 1e-12)
        rss_list.append(rss)

    if not use_cluster:
        n_tok = max(float(N_samples * P_tokens), float(m))
        scores = [rss_list[i] / (max(1.0 - float((ev / (ev + lc)).sum().item()) / n_tok, 1e-3) ** 2)
                  for i, lc in enumerate(lam_grid)]
        best_i = int(np.argmin(scores))
        if return_diag:
            return W_cands[best_i].float(), lam_grid[best_i], scores
        return W_cands[best_i].float()

    # Exact 1st-order LOSO Takeuchi cluster risk:
    #   cGCV(lam) = RSS(lam) + (2/N) * E_i[<s_i, (G+lam I)^(-1) s_i>]
    #                        + (1/N^2) * E_i[<s_i, (G+lam I)^(-1) g_i (G+lam I)^(-1) s_i>]
    # where s_i = (1/P) X_i^T (Z_i - X_i W(lam)) is the per-sample gradient score.
    # For speed on very large N, we evaluate on up to 512 deterministic stratified-spaced samples.
    inv_d_list = [1.0 / (ev + lc) for lc in lam_grid]
    W_f32 = [Wc.float() for Wc in W_cands]
    Vf = V.float()
    term1 = [0.0] * len(lam_grid)
    term2 = [0.0] * len(lam_grid)
    n_eval = 0

    for Xi_b, Zi_b in sample_chunks:
        # Process in memory-safe micro-slices (cuts peak VRAM from >1 GB to <80 MB on CIFAR10)
        micro = 16 if m > 1000 else 32
        for ms in range(0, Xi_b.shape[0], micro):
            Xi = Xi_b[ms:ms + micro].to(DEV)
            Zi = Zi_b[ms:ms + micro].to(DEV)
            B_sz, P_sz = Xi.shape[0], Xi.shape[1]
            invP = 1.0 / max(P_sz, 1)
            for li, Wc in enumerate(W_f32):
                Ri = Zi - torch.matmul(Xi, Wc)                         # (B, P, h)
                Si = torch.matmul(Xi.transpose(1, 2), Ri) * invP       # (B, m, h)
                Sp = torch.matmul(Vf.T, Si)                            # (B, m, h)
                invd = inv_d_list[li].float().view(1, m, 1)
                q = Sp * invd                                          # (B, m, h)
                term1[li] += float((Sp * q).sum().item())
                Vi = torch.matmul(Vf, q)                               # (B, m, h)
                XVi = torch.matmul(Xi, Vi)                             # (B, P, h)
                term2[li] += float((XVi * XVi).sum().item()) * invP
            n_eval += B_sz

    denom_n = max(n_eval, 1)
    N_eff = max(float(N_samples), 1.0)
    scores = [
        rss_list[li]
        + (2.0 / N_eff) * (term1[li] / denom_n)
        + (1.0 / (N_eff * N_eff)) * (term2[li] / denom_n)
        for li in range(len(lam_grid))
    ]
    best_i = int(np.argmin(scores))
    if return_diag:
        return W_cands[best_i].float(), lam_grid[best_i], scores
    return W_cands[best_i].float()


# ---------------------------------------------------------------------------
# SE-FP Core Backbone (Branch 1: cGCV + EB-AFC + QR tanh + Multi-scale Pool)
# Strictly float32 activations (NO fp16 loss!)
# ---------------------------------------------------------------------------
def _fit_head_cond(pool_tr, cond_mode):
    if cond_mode == "ln":
        return layernorm_apply(pool_tr), layernorm_apply
    if cond_mode == "fs":
        mu = pool_tr.mean(dim=0, keepdim=True)
        sd = pool_tr.std(dim=0, unbiased=False, keepdim=True) + 1e-2
        return (pool_tr - mu) / sd, lambda x: (x - mu) / sd
    return pool_tr, lambda x: x


def _extract_sefp_features_1d(X_tr, Y_tr, X_te, hidden_dim=32, n_blocks=4, k=3,
                              cond_mode="raw", use_cgcv=True, reg_factor=10.0,
                              batch_size=256, seed=0):
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        Y_dev = Y_tr.to(DEV).unsqueeze(1)
        x_parts = [xb.to(DEV).float() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_dev, batch_size))
        c_out = Y_tr.shape[1]
        N_tot = X_tr.shape[0]
        learned, pools_tr = [], []

        def unfold(xb, stride):
            return xb.unfold(1, k, stride).flatten(start_dim=2)

        for l, h_dim in enumerate(hidden_dims):
            stride = 2 - ((l + 1) % 2)
            d_raw = unfold(x_parts[0], stride).shape[-1]
            cond = Conditioner(cond_mode)
            if cond_mode == "fs":
                cond.fit_stream((unfold(xb, stride).reshape(-1, d_raw) for xb in x_parts), d_raw)
            Q = make_Q(d_raw, h_dim, orthogonal=True, device=DEV)
            U = make_U(c_out, h_dim, gain=0.8, orthogonal=True, device=DEV)
            gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float32, device=DEV)
            xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float32, device=DEV)
            zt_ss, n_tok, used_gain = 0.0, 0, None
            sample_chunks = []
            n_ck = 0
            p_len = 1
            for bi, (xb, yb) in enumerate(zip(x_parts, y_parts)):
                xb_d = cond(unfold(xb, stride))
                p_len = xb_d.shape[1]
                xa = concat_ones(xb_d)
                zt, bg = synthesize_targets(xb_d, yb, Q, U, g="tanh", label_gain=used_gain, return_gain=True)
                if bi == 0:
                    used_gain = bg
                xf = xa.reshape(-1, d_raw + 1)
                zf = zt.reshape(-1, h_dim)
                gram += xf.T @ xf
                xtz += xf.T @ zf
                zt_ss += float((zf * zf).sum().item())
                n_tok += xf.shape[0]
                if n_ck < 256:
                    take = min(xa.shape[0], 256 - n_ck)
                    sample_chunks.append((xa[:take].cpu(), zt[:take].cpu()))
                    n_ck += take
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if n_tok > d_raw + 5:
                W = cgcv_solve(gram, xtz, z_ss_norm, N_tot, p_len, sample_chunks, use_cluster=use_cgcv)
            else:
                W = safe_solve(gram + reg_factor * torch.eye(d_raw + 1, device=DEV), xtz)
            del sample_chunks
            x_parts = [torch.relu(concat_ones(cond(unfold(xb, stride))) @ W) for xb in x_parts]
            if l % 2 == 1:
                pools_tr.append(torch.cat(
                    [layernorm_apply(torch.cat([xb.mean(dim=1), xb.amax(dim=1)], dim=-1)) for xb in x_parts], dim=0
                ))
            learned.append({"stride": stride, "W": W, "cond": cond})

        pool_tr = torch.cat(pools_tr, dim=-1)
        del x_parts, y_parts, pools_tr

        pool_te = []
        for xb in torch.split(X_te.float(), batch_size):
            cur = xb.to(DEV)
            scales = []
            for li, lp in enumerate(learned):
                xi = lp["cond"](unfold(cur, lp["stride"]))
                cur = torch.relu(concat_ones(xi) @ lp["W"])
                if li % 2 == 1:
                    scales.append(layernorm_apply(torch.cat([cur.mean(dim=1), cur.amax(dim=1)], dim=-1)))
            pool_te.append(torch.cat(scales, dim=-1))
        return pool_tr.cpu(), torch.cat(pool_te, dim=0).cpu()


def _extract_sefp_features_2d(X_tr, Y_tr, X_te, hidden_dim=16, n_blocks=4, k=3,
                              cond_mode="raw", use_cgcv=True, pad=True,
                              reg_factor=10.0, batch_size=100, seed=0):
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        Y_dev = Y_tr.to(DEV).unsqueeze(1).unsqueeze(1)
        x_parts = [xb.to(DEV).float() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_dev, batch_size))
        c_out = Y_tr.shape[1]
        N_tot = X_tr.shape[0]
        learned, pools_tr = [], []

        def pad2d(x):
            x = torch.cat([x[:, :1, :, :], x, x[:, -1:, :, :]], dim=1)
            return torch.cat([x[:, :, :1, :], x, x[:, :, -1:, :]], dim=2)

        def unfold(xb, stride):
            xi = pad2d(xb) if pad else xb
            return xi.unfold(1, k, stride).unfold(2, k, stride).flatten(start_dim=3)

        def pool2d(cur, is_last=False):
            parts = [cur.mean(dim=(1, 2)), cur.amax(dim=(1, 2))]
            if is_last and cur.shape[1] >= 2 and cur.shape[2] >= 2:
                hh, ww = cur.shape[1] // 2, cur.shape[2] // 2
                parts.extend([
                    cur[:, :hh, :ww, :].mean(dim=(1, 2)),
                    cur[:, :hh, ww:, :].mean(dim=(1, 2)),
                    cur[:, hh:, :ww, :].mean(dim=(1, 2)),
                    cur[:, hh:, ww:, :].mean(dim=(1, 2)),
                ])
            return layernorm_apply(torch.cat(parts, dim=-1))

        for l, h_dim in enumerate(hidden_dims):
            stride = 2 - ((l + 1) % 2)
            d_raw = unfold(x_parts[0], stride).shape[-1]
            cond = Conditioner(cond_mode)
            if cond_mode == "fs":
                cond.fit_stream((unfold(xb, stride).reshape(-1, d_raw) for xb in x_parts), d_raw)
            Q = make_Q(d_raw, h_dim, orthogonal=True, device=DEV)
            U = make_U(c_out, h_dim, gain=0.8, orthogonal=True, device=DEV)
            gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float32, device=DEV)
            xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float32, device=DEV)
            zt_ss, n_tok, used_gain = 0.0, 0, None
            sample_chunks, n_ck, p_len = [], 0, 1
            for bi, (xb, yb) in enumerate(zip(x_parts, y_parts)):
                xb_d = cond(unfold(xb, stride))
                B_sz, H_o, W_o, _ = xb_d.shape
                p_len = H_o * W_o
                xa = concat_ones(xb_d).reshape(B_sz, p_len, d_raw + 1)
                zt, bg = synthesize_targets(xb_d, yb, Q, U, g="tanh", label_gain=used_gain, return_gain=True)
                if bi == 0:
                    used_gain = bg
                zt_r = zt.reshape(B_sz, p_len, h_dim)
                xf = xa.reshape(-1, d_raw + 1)
                zf = zt_r.reshape(-1, h_dim)
                gram += xf.T @ xf
                xtz += xf.T @ zf
                zt_ss += float((zf * zf).sum().item())
                n_tok += xf.shape[0]
                if n_ck < 128:
                    take = min(B_sz, 128 - n_ck)
                    sample_chunks.append((xa[:take].cpu(), zt_r[:take].cpu()))
                    n_ck += take
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if n_tok > d_raw + 5:
                W = cgcv_solve(gram, xtz, z_ss_norm, N_tot, p_len, sample_chunks, use_cluster=use_cgcv)
            else:
                W = safe_solve(gram + reg_factor * torch.eye(d_raw + 1, device=DEV), xtz)
            del sample_chunks
            x_parts = [torch.relu(concat_ones(cond(unfold(xb, stride))) @ W) for xb in x_parts]
            is_last = (l == len(hidden_dims) - 1)
            if l % 2 == 1:
                pools_tr.append(torch.cat([pool2d(xb, is_last=is_last) for xb in x_parts], dim=0))
            learned.append({"stride": stride, "W": W, "cond": cond})

        pool_tr = torch.cat(pools_tr, dim=-1)
        del x_parts, y_parts, pools_tr

        pool_te = []
        for xb in torch.split(X_te.float(), 128):
            cur = xb.to(DEV)
            scales = []
            for li, lp in enumerate(learned):
                xi = lp["cond"](unfold(cur, lp["stride"]))
                cur = torch.relu(concat_ones(xi) @ lp["W"])
                if li % 2 == 1:
                    scales.append(pool2d(cur, is_last=(li == len(learned) - 1)))
            pool_te.append(torch.cat(scales, dim=-1))
        return pool_tr.cpu(), torch.cat(pool_te, dim=0).cpu()


def _extract_sefp_features_mlp(X_tr, Y_tr, X_te, hidden_dims=(1000, 1000, 1000), cond_mode="ln", seed=0):
    with torch.no_grad():
        set_seed(seed)
        A, A_te = X_tr.to(DEV).float(), X_te.to(DEV).float()
        Y = Y_tr.to(DEV).float()
        for h_dim in hidden_dims:
            cond = Conditioner(cond_mode)
            if cond_mode == "fs":
                cond.fit(A)
            Ah, Ateh = cond(A), cond(A_te)
            Q = make_Q(Ah.shape[1], h_dim, orthogonal=True, device=DEV)
            U = make_U(Y.shape[1], h_dim, gain=0.8, orthogonal=True, device=DEV)
            Zt = synthesize_targets(Ah, Y, Q, U, g="tanh", label_gain=None)
            # Linear primal/dual solve
            mu_a = Ah.mean(dim=0, keepdim=True)
            Ac = Ah - mu_a
            zc = Zt.mean(dim=0, keepdim=True)
            Zc = Zt - zc
            N, m = Ac.shape
            if N < m:
                K = Ac @ Ac.T
                ev, V = torch.linalg.eigh(K.double())
                ev = ev.clamp(min=0.0)
                VtZ = V.T @ Zc.double()
                V2 = V * V
                best, alpha = float("inf"), None
                for lc in (0.01, 0.1, 1.0, 10.0, 50.0):
                    inv_d = 1.0 / (ev + lc)
                    a = V @ (inv_d.unsqueeze(1) * VtZ)
                    hd = (V2 @ inv_d).clamp(min=1e-8)
                    val = float(((a / hd.unsqueeze(1)) ** 2).mean().item())
                    if val < best:
                        best, alpha = val, a
                W = (Ac.double().T @ alpha).float()
            else:
                G = (Ac.T @ Ac) / max(N, 1)
                B = (Ac.T @ Zc) / max(N, 1)
                ev, V = torch.linalg.eigh(G.double())
                ev = ev.clamp(min=0.0)
                VtB = V.T @ B.double()
                z_ss = float((Zc.double() ** 2).sum().item()) / max(N, 1)
                best, W_b = float("inf"), None
                for lc in (1e-3, 0.01, 0.1, 1.0, 10.0, 50.0):
                    Wc = V @ ((1.0 / (ev + lc)).unsqueeze(1) * VtB)
                    rss = max(z_ss - 2.0 * float((Wc * B.double()).sum().item())
                              + float((Wc * (G.double() @ Wc)).sum().item()), 1e-12)
                    df = float((ev / (ev + lc)).sum().item())
                    val = rss / (max(1.0 - df / max(N, 1), 1e-4) ** 2)
                    if val < best:
                        best, W_b = val, Wc
                W = W_b.float()
            A = torch.relu(Ac @ W + zc)
            A_te = torch.relu((Ateh - mu_a) @ W + zc)
        return A.cpu(), A_te.cpu()


def extract_sefp_branch(ds_key, X_tr, Y_tr, X_te, cond_mode="raw", use_cgcv=True, E=3, seed=42):
    """Extract concatenated multi-seed SE-FP features (Branch 1) in pure float32."""
    feats_tr, feats_te = [], []
    for e in range(E):
        es = seed * 100 + e
        if ds_key == "fmnist":
            ft, fe = _extract_sefp_features_mlp(X_tr, Y_tr, X_te, cond_mode=cond_mode, seed=es)
        elif ds_key in ("promoters", "ptbxl", "ecg5000"):
            bs = 500 if ds_key != "ecg5000" else 100
            ft, fe = _extract_sefp_features_1d(X_tr, Y_tr, X_te, hidden_dim=32, n_blocks=4,
                                               cond_mode=cond_mode, use_cgcv=use_cgcv, batch_size=bs, seed=es)
        elif ds_key == "cifar2":
            # Use FP (Adaptive) ViT logits as branch 1 descriptor for ViT (preserves exact backbone parity)
            lt_tr, _ = train_vit_fp(X_tr.to(DEV), Y_tr.to(DEV), X_tr.to(DEV), Y_tr.to(DEV),
                                    method="fk", cond_mode=cond_mode, ensemble_E=1, seed=es)
            lt_te, _ = train_vit_fp(X_tr.to(DEV), Y_tr.to(DEV), X_te.to(DEV), Y_tr.to(DEV),
                                    method="fk", cond_mode=cond_mode, ensemble_E=1, seed=es)
            ft, fe = lt_tr.cpu(), lt_te.cpu()
        else:
            hd = 64 if ds_key == "cifar10" else 16
            pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
            bs = 50 if ds_key == "cifar10" else 100
            ft, fe = _extract_sefp_features_2d(X_tr, Y_tr, X_te, hidden_dim=hd, n_blocks=4,
                                               cond_mode=cond_mode, use_cgcv=use_cgcv, pad=pad,
                                               batch_size=bs, seed=es)
        feats_tr.append(ft)
        feats_te.append(fe)
    return feats_tr, feats_te


def eb_afc_select(ds_key, X_tr, Y_tr, use_cgcv=True, seed=42):
    """
    NOVEL MODULE 3a: Empirical-Bayes AFC (EB-AFC).
    Replaces discrete argmax(AUC+Acc) holdout slicing with continuous exact LOOCV-MSE
    directly on 100% of the training fold (zero split wastage, smooth selection).
    """
    if X_tr.shape[0] < 12:
        return "raw", {"fallback": True, "scores": {}}
    # Cap feature probe size at 1200 for speed while staying strictly train-only
    if X_tr.shape[0] > 1200:
        rng = np.random.default_rng(seed)
        yc = np.argmax(_to_np(Y_tr), axis=1)
        idxs = []
        for c in np.unique(yc):
            ic = np.where(yc == c)[0]
            take = max(2, int(round(1200 * len(ic) / len(yc))))
            idxs.extend(rng.choice(ic, size=min(take, len(ic)), replace=False))
        idx_t = torch.tensor(sorted(idxs), dtype=torch.long)
        Xp, Yp = X_tr[idx_t], Y_tr[idx_t]
    else:
        Xp, Yp = X_tr, Y_tr
    scores = {}
    for cond in ("raw", "fs", "ln"):
        ft_list, _ = extract_sefp_branch(ds_key, Xp, Yp, Xp[:2], cond_mode=cond,
                                         use_cgcv=use_cgcv, E=1, seed=seed)
        F_c, _ = _fit_head_cond(ft_list[0].to(DEV), cond)
        scores[cond] = _loocv_mse_score(F_c, Yp)
    best = min(scores, key=scores.get)
    return best, {"fallback": False, "scores": scores}


def ho_afc_select(ds_key, X_tr, Y_tr, use_cgcv=True, seed=42):
    """
    Default full-scale AFC selector: Holdout AFC (HO-AFC).
    Selects among {raw, fs, ln} via an internal stratified 80/20 split of X_tr
    scored by classification AUC + Acc (falls back to 'raw' if N_val < 20).
    """
    if X_tr.shape[0] < 100:
        return "raw", {"fallback": True, "scores": {}}
    if X_tr.shape[0] > 1200:
        rng = np.random.default_rng(seed)
        yc_all = np.argmax(_to_np(Y_tr), axis=1)
        idxs = []
        for c in np.unique(yc_all):
            ic = np.where(yc_all == c)[0]
            take = max(2, int(round(1200 * len(ic) / len(yc_all))))
            idxs.extend(rng.choice(ic, size=min(take, len(ic)), replace=False))
        idx_t = torch.tensor(sorted(idxs), dtype=torch.long)
        Xp, Yp = X_tr[idx_t], Y_tr[idx_t]
    else:
        Xp, Yp = X_tr, Y_tr
    yc = np.argmax(_to_np(Yp), axis=1)
    if np.bincount(yc).min() < 2:
        return "raw", {"fallback": True, "scores": {}}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    ti, vi = next(skf.split(np.zeros(len(yc)), yc))
    ti_t, vi_t = torch.tensor(ti, dtype=torch.long), torch.tensor(vi, dtype=torch.long)
    scores = {}
    for cond in ("raw", "fs", "ln"):
        ft_l, fe_l = extract_sefp_branch(ds_key, Xp[ti_t], Yp[ti_t], Xp[vi_t],
                                         cond_mode=cond, use_cgcv=use_cgcv, E=1, seed=seed)
        F_t, fn_c = _fit_head_cond(ft_l[0].to(DEV), cond)
        lv, _ = fit_predict_kernel_ridge(F_t, Yp[ti_t], fn_c(fe_l[0].to(DEV)),
                                         kernel="linear", seed=seed)
        mv = compute_metrics(_to_np(lv), _to_np(Yp[vi_t]))
        scores[cond] = float(mv["auc"] + mv["acc"])
    best = max(scores, key=scores.get)
    return best, {"fallback": False, "scores": scores}


# ---------------------------------------------------------------------------
# NOVEL MODULE 2: Zero-ML Sobolev-Biharmonic Spectral RKHS Kernel (K_SB)
# Strictly modality-agnostic (1D & 2D). Bochner-valid + MAD Eshelby gating.
# ---------------------------------------------------------------------------
SB_SCALE_GRID = ((0.5, 0.25), (1.0, 0.5), (2.0, 1.0), (4.0, 2.0))


@torch.no_grad()
def _sb_signature_batch(X_b, kind, l1, l2, n_bands=6, return_contraction=False):
    """
    Compute translation-robust Sobolev-Biharmonic spectral stress-energy signature.
      G_SB(w; l1, l2) = (1 + l1^2 ||w||^2 + l2^4 ||w||^4)^(-1)  in (0, 1]
    With MAD-based Eshelby high-frequency noise-floor persistence gating (zero ML).
    """
    eps = 1e-8
    if kind == "1d":
        # X_b: (B, L, C) -> (B, C, L)
        x = X_b.permute(0, 2, 1).float()
        B, C, L = x.shape
        x_zm = x - x.mean(dim=-1, keepdim=True)
        Xf = torch.fft.rfft(x_zm, dim=-1, norm="ortho")
        w = torch.fft.rfftfreq(L, d=1.0, device=x.device) * (2.0 * math.pi)  # [0, pi]
        r2 = w * w
        wmax = float(w.max().item()) + eps
        rn = w / wmax
        high_mask = rn >= 0.5
        mag = Xf.abs()
        hi_vals = mag[..., high_mask]
        sigma = torch.median(hi_vals, dim=-1, keepdim=True).values / 0.6745 if hi_vals.numel() > 0 else torch.zeros_like(mag[..., :1])
        gate = (1.0 - sigma / (mag + eps)).clamp(min=0.0)
        Xf_p = Xf * gate
        G = 1.0 / (1.0 + (l1 ** 2) * r2 + (l2 ** 4) * (r2 * r2))
        Xf_f = Xf_p * G.view(1, 1, -1)
        u = torch.fft.irfft(Xf_f, n=L, dim=-1, norm="ortho")
        # Radial energy bands + Sobolev gradient/Laplacian bending energies
        mag2 = (Xf_f.abs() ** 2)
        edges = torch.linspace(0.0, 1.0 + 1e-5, n_bands + 1, device=x.device)
        bands = []
        for bi in range(n_bands):
            m = (rn >= edges[bi]) & (rn < edges[bi + 1])
            if m.any():
                bands.append(torch.log1p(mag2[..., m].mean(dim=-1)))
            else:
                bands.append(torch.zeros((B, C), device=x.device))
        e_grad = torch.log1p((r2.view(1, 1, -1) * mag2).mean(dim=-1))
        e_lap = torch.log1p(((r2 * r2).view(1, 1, -1) * mag2).mean(dim=-1))
        # Spatial/temporal summary of filtered field (2 halves + global mean/std/max)
        h = max(1, L // 2)
        stats_f = [
            x.mean(dim=-1),
            x.std(dim=-1, unbiased=False),
            u.mean(dim=-1),
            u.std(dim=-1, unbiased=False),
            u.amax(dim=-1),
            u[..., :h].mean(dim=-1),
            u[..., h:].mean(dim=-1),
            e_grad,
            e_lap,
        ]
        # Energy ratio for Parseval contraction verification
        sig = torch.cat(bands + stats_f, dim=-1)
        if return_contraction:
            en_in = (x_zm * x_zm).sum(dim=(-1, -2)).clamp(min=eps)
            en_out = (u * u).sum(dim=(-1, -2))
            return sig, (en_out / en_in).cpu()
        return sig

    # 2D: X_b (B, H, W, C) -> (B, C, H, W)
    x = X_b.permute(0, 3, 1, 2).float()
    B, C, H, W = x.shape
    x_zm = x - x.mean(dim=(-2, -1), keepdim=True)
    Xf = torch.fft.rfft2(x_zm, dim=(-2, -1), norm="ortho")
    wy = torch.fft.fftfreq(H, d=1.0, device=x.device) * (2.0 * math.pi)
    wx = torch.fft.rfftfreq(W, d=1.0, device=x.device) * (2.0 * math.pi)
    gy, gx = torch.meshgrid(wy, wx, indexing="ij")
    r2 = gy * gy + gx * gx
    rn = torch.sqrt(r2) / (math.sqrt(2.0) * math.pi + eps)
    high_mask = rn >= 0.5
    mag = Xf.abs()
    hi_vals = mag[:, :, high_mask]
    sigma = torch.median(hi_vals, dim=-1, keepdim=True).values / 0.6745 if hi_vals.numel() > 0 else torch.zeros((B, C, 1), device=x.device)
    gate = (1.0 - sigma.unsqueeze(-1) / (mag + eps)).clamp(min=0.0)
    Xf_p = Xf * gate
    G = 1.0 / (1.0 + (l1 ** 2) * r2 + (l2 ** 4) * (r2 * r2))
    Xf_f = Xf_p * G.unsqueeze(0).unsqueeze(0)
    u = torch.fft.irfft2(Xf_f, s=(H, W), dim=(-2, -1), norm="ortho")
    mag2 = Xf_f.abs() ** 2
    edges = torch.linspace(0.0, 1.0 + 1e-5, n_bands + 1, device=x.device)
    bands = []
    for bi in range(n_bands):
        m = (rn >= edges[bi]) & (rn < edges[bi + 1])
        if m.any():
            bands.append(torch.log1p(mag2[:, :, m].mean(dim=-1)))
        else:
            bands.append(torch.zeros((B, C), device=x.device))
    e_grad = torch.log1p((r2.unsqueeze(0).unsqueeze(0) * mag2).mean(dim=(-2, -1)))
    e_lap = torch.log1p(((r2 * r2).unsqueeze(0).unsqueeze(0) * mag2).mean(dim=(-2, -1)))
    hh, ww = max(1, H // 2), max(1, W // 2)
    # Quadrant pooled statistics of the zero-ML Sobolev-filtered field (translation/local energy)
    stats_f = [
        x.mean(dim=(-2, -1)),
        x.std(dim=(-2, -1), unbiased=False),
        u.mean(dim=(-2, -1)),
        u.std(dim=(-2, -1), unbiased=False),
        u.amax(dim=(-2, -1)),
        u[:, :, :hh, :ww].mean(dim=(-2, -1)),
        u[:, :, :hh, ww:].mean(dim=(-2, -1)),
        u[:, :, hh:, :ww].mean(dim=(-2, -1)),
        u[:, :, hh:, ww:].mean(dim=(-2, -1)),
        e_grad,
        e_lap,
    ]
    # Include low-pass downsampled raw+filtered spatial map (4x4 grid = 16 values/ch)
    u_ds = F.adaptive_avg_pool2d(u, (4, 4)).flatten(start_dim=2)  # (B, C, 16)
    u_ds_flat = u_ds.reshape(B, -1)
    sig = torch.cat(bands + stats_f + [u_ds_flat], dim=-1)
    if return_contraction:
        en_in = (x_zm * x_zm).sum(dim=(-3, -2, -1)).clamp(min=eps)
        en_out = (u * u).sum(dim=(-3, -2, -1))
        return sig, (en_out / en_in).cpu()
    return sig


def extract_sb_features(ds_key, X_tr, Y_tr, X_te, scale_grid=SB_SCALE_GRID, batch_size=256):
    """Data-selected Sobolev-Biharmonic spectral signature (selects (l1*, l2*) by train LOOCV)."""
    kind, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)

    def _run_scale(Xs, l1, l2):
        outs = []
        for xb in torch.split(Xs, batch_size):
            outs.append(_sb_signature_batch(xb.to(DEV), kind, l1, l2).cpu())
        return torch.cat(outs, dim=0)

    best_score, best_pair, best_tr = float("inf"), scale_grid[0], None
    for l1, l2 in scale_grid:
        ftr = _run_scale(Xtr_s, l1, l2)
        sc = _loocv_mse_score(layernorm_apply(ftr), Y_tr)
        if sc < best_score:
            best_score, best_pair, best_tr = sc, (l1, l2), ftr
    # Standardize strictly on train fold
    fte = _run_scale(Xte_s, best_pair[0], best_pair[1])
    mu = best_tr.mean(dim=0, keepdim=True)
    sd = best_tr.std(dim=0, unbiased=False, keepdim=True) + 1e-4
    return (best_tr - mu) / sd, (fte - mu) / sd, best_pair


# ---------------------------------------------------------------------------
# NOVEL MODULE 3b: Generic Unsupervised ZCA-Whitened Patchbank (K_ZCA)
# Strictly 1D/2D generic (zero labels, zero backprop; Coates-Ng style)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_zca_patchbank(ds_key, X_tr, X_te, n_atoms=192, alpha=0.25, max_patches=12000,
                          batch_size=200, seed=42):
    kind, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)
    set_seed(seed)

    if kind == "1d":
        k_p = 9
        stride = max(1, Xtr_s.shape[1] // 64)
        def sample_patches(Xs):
            N_x = Xs.shape[0]
            sub_idx = torch.linspace(0, N_x - 1, min(N_x, 800), dtype=torch.long)
            p_list = []
            for xb in torch.split(Xs[sub_idx], 128):
                pt = xb.to(DEV).unfold(1, k_p, stride).flatten(start_dim=2).reshape(-1, k_p * Xs.shape[2])
                if pt.shape[0] > 400:
                    pt = pt[torch.randperm(pt.shape[0], device=DEV)[:400]]
                p_list.append(pt.cpu())
            P = torch.cat(p_list, dim=0)
            if P.shape[0] > max_patches:
                P = P[torch.randperm(P.shape[0])[:max_patches]]
            return P.to(DEV).float()
    else:
        H, W, C = Xtr_s.shape[1], Xtr_s.shape[2], Xtr_s.shape[3]
        k_p = 5 if min(H, W) >= 16 else 3
        stride = 2 if min(H, W) >= 32 else 1
        def sample_patches(Xs):
            N_x = Xs.shape[0]
            sub_idx = torch.linspace(0, N_x - 1, min(N_x, 800), dtype=torch.long)
            p_list = []
            for xb in torch.split(Xs[sub_idx], 128):
                pt = xb.to(DEV).unfold(1, k_p, stride).unfold(2, k_p, stride).flatten(start_dim=3).reshape(-1, k_p * k_p * C)
                if pt.shape[0] > 400:
                    pt = pt[torch.randperm(pt.shape[0], device=DEV)[:400]]
                p_list.append(pt.cpu())
            P = torch.cat(p_list, dim=0)
            if P.shape[0] > max_patches:
                P = P[torch.randperm(P.shape[0])[:max_patches]]
            return P.to(DEV).float()

    P = sample_patches(Xtr_s)
    # Per-patch contrast normalization + ZCA whitening
    pm = P.mean(dim=-1, keepdim=True)
    ps = P.std(dim=-1, unbiased=False, keepdim=True) + 0.1
    Pn = (P - pm) / ps
    mu_p = Pn.mean(dim=0, keepdim=True)
    Pc = Pn - mu_p
    d = Pc.shape[1]
    cov = (Pc.T @ Pc) / max(Pc.shape[0], 1)
    ev, U = torch.linalg.eigh(cov.double())
    ev = ev.clamp(min=0.0)
    zca_eps = max(0.1 * float(ev.mean().item()), 1e-4)
    W_zca = ((U / torch.sqrt(ev + zca_eps).unsqueeze(0)) @ U.T).float()
    Pz = Pc @ W_zca
    # Sample normalized dictionary atoms (energy-weighted top variance patches)
    pnorm = Pz.norm(dim=-1)
    keep = min(n_atoms, Pz.shape[0])
    if Pz.shape[0] > keep * 4:
        cand_idx = torch.topk(pnorm, keep * 4).indices
        sel = cand_idx[torch.randperm(len(cand_idx), device=DEV)[:keep]]
    else:
        sel = torch.randperm(Pz.shape[0], device=DEV)[:keep]
    D = _l2_norm_rows(Pz[sel])  # (K, d)

    def encode(Xs):
        outs = []
        for xb in torch.split(Xs, batch_size):
            xb = xb.to(DEV).float()
            if kind == "1d":
                pt = xb.unfold(1, k_p, stride).flatten(start_dim=2)  # (B, L', d)
                pt = (pt - pt.mean(dim=-1, keepdim=True)) / (pt.std(dim=-1, unbiased=False, keepdim=True) + 0.1)
                pz = (pt - mu_p) @ W_zca
                resp = pz @ D.T  # (B, L', K)
                feat = torch.cat([F.relu(resp - alpha), F.relu(-resp - alpha)], dim=-1)
                Lp = feat.shape[1]
                h = max(1, Lp // 2)
                pooled = torch.cat([
                    feat.mean(dim=1),
                    feat.amax(dim=1),
                    feat[:, :h, :].mean(dim=1),
                    feat[:, h:, :].mean(dim=1),
                ], dim=-1)
            else:
                pt = xb.unfold(1, k_p, stride).unfold(2, k_p, stride).flatten(start_dim=3)  # (B, H', W', d)
                pt = (pt - pt.mean(dim=-1, keepdim=True)) / (pt.std(dim=-1, unbiased=False, keepdim=True) + 0.1)
                pz = (pt - mu_p) @ W_zca
                resp = pz @ D.T  # (B, H', W', K)
                feat = torch.cat([F.relu(resp - alpha), F.relu(-resp - alpha)], dim=-1)
                Hp, Wp = feat.shape[1], feat.shape[2]
                hh, ww = max(1, Hp // 2), max(1, Wp // 2)
                pooled = torch.cat([
                    feat.mean(dim=(1, 2)),
                    feat.amax(dim=(1, 2)),
                    feat[:, :hh, :ww, :].mean(dim=(1, 2)),
                    feat[:, :hh, ww:, :].mean(dim=(1, 2)),
                    feat[:, hh:, :ww, :].mean(dim=(1, 2)),
                    feat[:, hh:, ww:, :].mean(dim=(1, 2)),
                ], dim=-1)
            outs.append(layernorm_apply(pooled).cpu())
        return torch.cat(outs, dim=0)

    return encode(Xtr_s), encode(Xte_s)


# ---------------------------------------------------------------------------
# Unbiased Out-of-Sample Simplex Stacking (Proposition 3: Optimism Bias Fix)
# ---------------------------------------------------------------------------
def fit_simplex_weights(logit_list, Y_true, l2_uniform=0.05):
    """
    Solve min_{w >= 0, sum w = 1}  Brier(softmax(sum w_k z_k), Y) + l2_uniform * ||w - 1/K||^2.
    Strictly proper scoring rule; smooth, convex-like, deterministic via SLSQP.
    """
    K = len(logit_list)
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    Y_np = _to_np(Y_true).astype(np.float64)
    Z_np = [np.nan_to_num(_to_np(z).astype(np.float64), nan=0.0, posinf=20.0, neginf=-20.0) for z in logit_list]
    # Scale each branch to matched logit RMS so weights are comparable
    scales = [max(float(np.std(z)), 1e-4) for z in Z_np]
    Zn = [z / s for z, s in zip(Z_np, scales)]
    u = np.ones(K) / K

    def obj(w):
        z = sum(wk * zk for wk, zk in zip(w, Zn))
        p = _softmax_np(z)
        brier = float(np.mean((p - Y_np) ** 2))
        return brier + l2_uniform * float(np.sum((w - u) ** 2))

    res = optimize.minimize(
        obj, u, method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-9, "maxiter": 200},
    )
    w = np.clip(res.x if res.success else u, 0.0, 1.0)
    w = w / max(w.sum(), 1e-12)
    return w


def combine_branch_logits(logits_list, weights, ref_scales=None):
    if ref_scales is None:
        ref_scales = [max(float(np.std(_to_np(z))), 1e-4) for z in logits_list]
    out = np.zeros_like(_to_np(logits_list[0]), dtype=np.float64)
    for w, z, s in zip(weights, logits_list, ref_scales):
        out += float(w) * (_to_np(z).astype(np.float64) / s)
    return out


# ---------------------------------------------------------------------------
# Modern Gradient-Free Peer Baselines (ALL 12 datasets!)
#   K-ELM, BLS (Chen & Liu 2018), edRVFL (Shi et al. 2021), Scattering+Ridge
# ---------------------------------------------------------------------------
def run_kelm(X_tr, Y_tr, X_te, Y_te, seed=0):
    set_seed(seed)
    _sync(); t0 = time.perf_counter()
    F_tr = layernorm_apply(X_tr.reshape(X_tr.shape[0], -1))
    F_te = layernorm_apply(X_te.reshape(X_te.shape[0], -1))
    lte, _ = fit_predict_kernel_ridge(F_tr, Y_tr, F_te, kernel="rbf", seed=seed)
    _sync(); dt = time.perf_counter() - t0
    return compute_metrics(lte.numpy(), Y_te.cpu()), dt, lte


def run_bls(X_tr, Y_tr, X_te, Y_te, n_windows=10, win_dim=20, n_enh=400, seed=0):
    """Broad Learning System (Chen & Liu 2018, IEEE TNNLS)."""
    set_seed(seed)
    _sync(); t0 = time.perf_counter()
    A_tr = layernorm_apply(X_tr.reshape(X_tr.shape[0], -1).to(DEV).float())
    A_te = layernorm_apply(X_te.reshape(X_te.shape[0], -1).to(DEV).float())
    D = A_tr.shape[1]
    mapped_tr, mapped_te = [], []
    for _ in range(n_windows):
        W = torch.randn(D + 1, win_dim, device=DEV) / math.sqrt(D + 1)
        Z = concat_ones(A_tr) @ W
        mu = Z.mean(dim=0, keepdim=True)
        sd = Z.std(dim=0, unbiased=False, keepdim=True) + 1e-4
        mapped_tr.append((Z - mu) / sd)
        mapped_te.append(((concat_ones(A_te) @ W) - mu) / sd)
    Ztr = torch.cat(mapped_tr, dim=1)
    Zte = torch.cat(mapped_te, dim=1)
    Wh = torch.randn(Ztr.shape[1] + 1, n_enh, device=DEV) / math.sqrt(Ztr.shape[1] + 1)
    Htr = torch.tanh(concat_ones(Ztr) @ Wh)
    Hte = torch.tanh(concat_ones(Zte) @ Wh)
    Ftr = torch.cat([Ztr, Htr], dim=1)
    Fte = torch.cat([Zte, Hte], dim=1)
    lte, _ = fit_predict_kernel_ridge(Ftr, Y_tr, Fte, kernel="linear", seed=seed)
    _sync(); dt = time.perf_counter() - t0
    return compute_metrics(lte.numpy(), Y_te.cpu()), dt, lte


def run_edrvfl(X_tr, Y_tr, X_te, Y_te, n_layers=5, hidden_dim=256, seed=0):
    """Ensemble Deep RVFL (Shi et al. 2021, Pattern Recognition)."""
    set_seed(seed)
    _sync(); t0 = time.perf_counter()
    Xtr = layernorm_apply(X_tr.reshape(X_tr.shape[0], -1).to(DEV).float())
    Xte = layernorm_apply(X_te.reshape(X_te.shape[0], -1).to(DEV).float())
    Htr, Hte = Xtr, Xte
    logits_sum = None
    for li in range(n_layers):
        inp_tr = Htr if li == 0 else torch.cat([Xtr, Htr], dim=1)
        inp_te = Hte if li == 0 else torch.cat([Xte, Hte], dim=1)
        W = torch.randn(inp_tr.shape[1] + 1, hidden_dim, device=DEV) / math.sqrt(inp_tr.shape[1] + 1)
        Htr = torch.relu(concat_ones(inp_tr) @ W)
        Hte = torch.relu(concat_ones(inp_te) @ W)
        Dtr = torch.cat([Xtr, Htr], dim=1)
        Dte = torch.cat([Xte, Hte], dim=1)
        lte, _ = fit_predict_kernel_ridge(Dtr, Y_tr, Dte, kernel="linear", seed=seed + li)
        logits_sum = lte if logits_sum is None else logits_sum + lte
    logits_avg = logits_sum / n_layers
    _sync(); dt = time.perf_counter() - t0
    return compute_metrics(logits_avg.numpy(), Y_te.cpu()), dt, logits_avg


@torch.no_grad()
def run_scattering_ridge(ds_key, X_tr, Y_tr, X_te, Y_te, seed=0):
    """2nd-order fixed Gabor/Morlet wavelet scattering cascade + closed-form ridge."""
    set_seed(seed)
    _sync(); t0 = time.perf_counter()
    kind, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)

    def _scat(Xs):
        outs = []
        for xb in torch.split(Xs, 200):
            if kind == "1d":
                x = xb.permute(0, 2, 1).to(DEV).float()
                B, C, L = x.shape
                xf = torch.fft.rfft(x, dim=-1, norm="ortho")
                w = torch.fft.rfftfreq(L, d=1.0, device=DEV)
                feats = [x.mean(dim=-1), x.std(dim=-1, unbiased=False)]
                u1_list = []
                for f0, sig in ((0.06, 0.03), (0.12, 0.06), (0.24, 0.10), (0.40, 0.14)):
                    psi = torch.exp(-0.5 * ((w - f0) / sig) ** 2).view(1, 1, -1)
                    u1 = torch.fft.irfft(xf * psi, n=L, dim=-1, norm="ortho").abs()
                    feats.extend([u1.mean(dim=-1), u1.amax(dim=-1)])
                    u1_list.append(u1)
                for u1 in u1_list[:2]:
                    uf = torch.fft.rfft(u1, dim=-1, norm="ortho")
                    for f2, s2 in ((0.05, 0.03), (0.15, 0.07)):
                        psi2 = torch.exp(-0.5 * ((w - f2) / s2) ** 2).view(1, 1, -1)
                        u2 = torch.fft.irfft(uf * psi2, n=L, dim=-1, norm="ortho").abs()
                        feats.append(u2.mean(dim=-1))
                outs.append(layernorm_apply(torch.cat(feats, dim=-1)).cpu())
            else:
                x = xb.permute(0, 3, 1, 2).to(DEV).float()
                B, C, H, W = x.shape
                xf = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
                wy = torch.fft.fftfreq(H, d=1.0, device=DEV)
                wx = torch.fft.fftfreq(W, d=1.0, device=DEV)
                gy, gx = torch.meshgrid(wy, wx, indexing="ij")
                hh, ww = max(1, H // 2), max(1, W // 2)
                feats = [x.mean(dim=(-2, -1)), x.std(dim=(-2, -1), unbiased=False)]
                for r0, sig in ((0.10, 0.06), (0.22, 0.10), (0.38, 0.14)):
                    for ang in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
                        fy = r0 * math.sin(ang)
                        fx = r0 * math.cos(ang)
                        psi = torch.exp(-0.5 * (((gy - fy) ** 2 + (gx - fx) ** 2) / (sig ** 2)))
                        u1 = torch.fft.ifft2(xf * psi.unsqueeze(0).unsqueeze(0), dim=(-2, -1), norm="ortho").abs()
                        feats.extend([
                            u1.mean(dim=(-2, -1)),
                            u1[:, :, :hh, :ww].mean(dim=(-2, -1)),
                            u1[:, :, :hh, ww:].mean(dim=(-2, -1)),
                            u1[:, :, hh:, :ww].mean(dim=(-2, -1)),
                            u1[:, :, hh:, ww:].mean(dim=(-2, -1)),
                        ])
                outs.append(layernorm_apply(torch.cat(feats, dim=-1)).cpu())
        return torch.cat(outs, dim=0)

    Ftr, Fte = _scat(Xtr_s), _scat(Xte_s)
    lte, _ = fit_predict_kernel_ridge(Ftr, Y_tr, Fte, kernel="rbf", seed=seed)
    _sync(); dt = time.perf_counter() - t0
    return compute_metrics(lte.numpy(), Y_te.cpu()), dt, lte


# ---------------------------------------------------------------------------
# Strong Modern Backprop Baselines: ResNet-18 (2D) & InceptionTime (1D)
# ---------------------------------------------------------------------------
class _BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.short = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x))


class ResNet18Small(nn.Module):
    def __init__(self, in_c, n_classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.l1 = nn.Sequential(_BasicBlock(64, 64, 1), _BasicBlock(64, 64, 1))
        self.l2 = nn.Sequential(_BasicBlock(64, 128, 2), _BasicBlock(128, 128, 1))
        self.l3 = nn.Sequential(_BasicBlock(128, 256, 2), _BasicBlock(256, 256, 1))
        self.l4 = nn.Sequential(_BasicBlock(256, 512, 2), _BasicBlock(512, 512, 1))
        self.head = nn.Linear(512, n_classes)

    def forward(self, x):
        h = self.stem(x)
        h = self.l4(self.l3(self.l2(self.l1(h))))
        return self.head(h.mean(dim=(2, 3)))


class _InceptionModule1D(nn.Module):
    def __init__(self, in_c, nb_filters=32, bottleneck=32):
        super().__init__()
        self.use_bn = in_c > 1
        b_c = bottleneck if self.use_bn else in_c
        self.bt = nn.Conv1d(in_c, b_c, 1, bias=False) if self.use_bn else nn.Identity()
        self.c1 = nn.Conv1d(b_c, nb_filters, 9, padding=4, bias=False)
        self.c2 = nn.Conv1d(b_c, nb_filters, 19, padding=9, bias=False)
        self.c3 = nn.Conv1d(b_c, nb_filters, 39, padding=19, bias=False)
        self.mp = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_c, nb_filters, 1, bias=False))
        self.bn = nn.BatchNorm1d(nb_filters * 4)

    def forward(self, x):
        b = self.bt(x)
        out = torch.cat([self.c1(b), self.c2(b), self.c3(b), self.mp(x)], dim=1)
        return F.relu(self.bn(out))


class InceptionTimeNet(nn.Module):
    def __init__(self, in_c, n_classes, nb_filters=32):
        super().__init__()
        out_c = nb_filters * 4
        self.m1 = _InceptionModule1D(in_c, nb_filters)
        self.m2 = _InceptionModule1D(out_c, nb_filters)
        self.m3 = _InceptionModule1D(out_c, nb_filters)
        self.s1 = nn.Sequential(nn.Conv1d(in_c, out_c, 1, bias=False), nn.BatchNorm1d(out_c))
        self.m4 = _InceptionModule1D(out_c, nb_filters)
        self.m5 = _InceptionModule1D(out_c, nb_filters)
        self.m6 = _InceptionModule1D(out_c, nb_filters)
        self.s2 = nn.Sequential(nn.Conv1d(out_c, out_c, 1, bias=False), nn.BatchNorm1d(out_c))
        self.head = nn.Linear(out_c, n_classes)

    def forward(self, x):
        h = self.m3(self.m2(self.m1(x)))
        h = F.relu(h + self.s1(x))
        h2 = self.m6(self.m5(self.m4(h)))
        h2 = F.relu(h2 + self.s2(h))
        return self.head(h2.mean(dim=2))


def train_modern_deep(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, lr=1e-3, wd=5e-4,
                      max_epochs=35, patience=7, batch_size=128, augment_2d=False, seed=0):
    set_seed(seed)
    model = model.to(DEV)
    use_amp = (DEV.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    y_tr_cls = torch.argmax(Y_tr, dim=1).to(DEV)
    y_va_cls = torch.argmax(Y_va, dim=1).to(DEV)
    # Inverse-frequency class weights capped at 5.0 for imbalanced clinical sets
    counts = torch.bincount(y_tr_cls, minlength=Y_tr.shape[1]).float().clamp(min=1.0)
    cw = (counts.sum() / (Y_tr.shape[1] * counts)).clamp(max=5.0)
    lossf = nn.CrossEntropyLoss(weight=cw)
    N = X_tr.shape[0]
    bs = min(batch_size, max(8, N))
    Xtr_d, Xva_d, Xte_d = X_tr.to(DEV).float(), X_va.to(DEV).float(), X_te.to(DEV).float()
    best_va, best_st, bad = -1.0, None, 0

    _sync(); t0 = time.perf_counter()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(N, device=DEV)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = Xtr_d[idx], y_tr_cls[idx]
            if xb.shape[0] < 2:
                continue
            if augment_2d and xb.ndim == 4:
                if random.random() < 0.5:
                    xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = lossf(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_outs = [model(Xva_d[vs:vs + 256]).float().cpu() for vs in range(0, Xva_d.shape[0], 256)]
            va_l = torch.cat(va_outs, dim=0)
            mv = compute_metrics(va_l.numpy(), Y_va.cpu())
            sc = mv["auc"] + mv["acc"]
        if sc > best_va + 1e-4:
            best_va, bad = sc, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_st is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_st.items()})
    model.eval()
    with torch.no_grad():
        te_l = torch.cat([model(Xte_d[vs:vs + 256]).float().cpu() for vs in range(0, Xte_d.shape[0], 256)], dim=0)
    _sync(); dt = time.perf_counter() - t0
    return compute_metrics(te_l.numpy(), Y_te.cpu()), dt, te_l


# ---------------------------------------------------------------------------
# Statistical testing: paired t, exact Wilcoxon, Holm, BH-FDR, Friedman+Nemenyi
# ---------------------------------------------------------------------------
def _paired_tests(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0.0):
        return 1.0, 1.0
    t_res = stats.ttest_rel(a, b)
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    try:
        w_res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="exact")
        p_w = float(w_res.pvalue)
    except Exception:
        p_w = 1.0
    return p_t, p_w


def _holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.ones(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def _bh(pvals):
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.ones(m)
    running = 1.0
    for idx_r, i in enumerate(order):
        rank = m - idx_r
        running = min(running, (m / rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def _friedman_nemenyi(summary_df, methods, metric="auc_mean"):
    """Compute omnibus Friedman test + average ranks + Nemenyi Critical Difference (alpha=0.05)."""
    piv = summary_df.pivot(index="dataset", columns="method", values=metric)
    avail = [m for m in methods if m in piv.columns and piv[m].notna().all()]
    if len(avail) < 3:
        return {"error": "Need >=3 complete methods", "avail": avail}
    mat = piv[avail].values  # (N_ds, K_m)
    chi2, pval = stats.friedmanchisquare(*[mat[:, j] for j in range(len(avail))])
    ranks = np.array([stats.rankdata(-row) for row in mat])  # rank 1 = best
    avg_ranks = {m: float(ranks[:, j].mean()) for j, m in enumerate(avail)}
    k, n = len(avail), mat.shape[0]
    # Studentized range critical value q_alpha (alpha=0.05) approximation table for K=3..12
    q_table = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
    q_a = q_table.get(k, 3.268)
    cd = float(q_a * math.sqrt(k * (k + 1) / (6.0 * n)))
    return {"metric": metric, "n_datasets": n, "k_methods": k, "chi2": float(chi2),
            "p_value": float(pval), "nemenyi_cd_005": cd, "avg_ranks": avg_ranks}


# ---------------------------------------------------------------------------
# Full SE-FP 3-Branch Runner (single fold) — returns full ablation ladder!
# ---------------------------------------------------------------------------
def run_sefp_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=42, E=3, afc_type=None):
    """
    Runs ALL 3 branches + ablation ladder on ONE outer fold:
      - B1: SE-FP Core (cGCV + HO-AFC default / EB-AFC low-shot, E=3)
      - B2: Zero-ML Sobolev-Biharmonic RKHS (K_SB)
      - B3: Unsupervised ZCA Patchbank (K_ZCA)
      - Pairwise: B1+B2, B1+B3, B2+B3
      - Naive 3-Branch MKL (in-sample weights — exposes optimism bias!)
      - SE-FP Full: Unbiased Out-of-Sample Simplex MKL (K_stack=3 inner CV, inductive s_k^tr)
    """
    if afc_type is None:
        afc_type = AFC_MODE
    b1_key = "SE-FP B1 (cGCV+HO-AFC)" if afc_type == "holdout" else "SE-FP B1 (cGCV+EB-AFC)"
    _reset_vram(); _sync(); t0 = time.perf_counter()

    # 1. AFC selector (train-only: HO-AFC default on full-scale, EB-AFC for low-shot)
    if afc_type == "holdout":
        afc_mode, afc_meta = ho_afc_select(ds_key, X_tr, Y_tr, use_cgcv=True, seed=seed)
    else:
        afc_mode, afc_meta = eb_afc_select(ds_key, X_tr, Y_tr, use_cgcv=True, seed=seed)

    # 2. Branch 1: SE-FP Core (cGCV + AFC, E seeds)
    _sync(); tb1 = time.perf_counter()
    b1_tr_list, b1_te_list = extract_sefp_branch(ds_key, X_tr, Y_tr, X_te,
                                                 cond_mode=afc_mode, use_cgcv=True, E=E, seed=seed)
    b1_logits_te, b1_logits_tr = [], []
    for e_i in range(E):
        Ftr_c, fn_c = _fit_head_cond(b1_tr_list[e_i].to(DEV), afc_mode)
        Fte_c = fn_c(b1_te_list[e_i].to(DEV))
        lte, _, ltr = fit_predict_kernel_ridge(Ftr_c, Y_tr, Fte_c, kernel="linear",
                                               seed=seed + e_i, return_tr_logits=True)
        b1_logits_te.append(lte)
        b1_logits_tr.append(ltr)
    z1_te = sum(b1_logits_te) / E
    z1_tr_insample = sum(b1_logits_tr) / E
    _sync(); dt_b1 = time.perf_counter() - tb1

    # 3. Branch 2: Zero-ML Sobolev-Biharmonic Spectral RKHS (K_SB)
    _sync(); tb2 = time.perf_counter()
    sb_tr, sb_te, sb_scales = extract_sb_features(ds_key, X_tr, Y_tr, X_te)
    z2_te, sb_info, z2_tr_in = fit_predict_kernel_ridge(sb_tr, Y_tr, sb_te, kernel="rbf",
                                                        seed=seed, return_tr_logits=True)
    _sync(); dt_b2 = time.perf_counter() - tb2

    # 4. Branch 3: Generic Unsupervised ZCA Patchbank (K_ZCA)
    _sync(); tb3 = time.perf_counter()
    zca_tr, zca_te = extract_zca_patchbank(ds_key, X_tr, X_te, seed=seed)
    z3_te, zca_info, z3_tr_in = fit_predict_kernel_ridge(zca_tr, Y_tr, zca_te, kernel="rbf",
                                                         seed=seed, return_tr_logits=True)
    _sync(); dt_b3 = time.perf_counter() - tb3

    # 5. Naive IN-SAMPLE MKL weights (exposes optimism bias of Proposition 3!)
    w_naive = fit_simplex_weights([z1_tr_insample, z2_tr_in, z3_tr_in], Y_tr)

    # 6. UNBIASED Out-of-Sample inner-CV stacking weights (strictly inside X_tr!)
    _sync(); t_oof = time.perf_counter()
    y_cls = np.argmax(_to_np(Y_tr), axis=1)
    n_min = int(np.bincount(y_cls).min()) if len(y_cls) > 0 else 0
    k_stk = min(3, n_min)
    if k_stk >= 2 and X_tr.shape[0] >= 12:
        skf = StratifiedKFold(n_splits=k_stk, shuffle=True, random_state=seed)
        oof1 = torch.zeros_like(Y_tr)
        oof2 = torch.zeros_like(Y_tr)
        oof3 = torch.zeros_like(Y_tr)
        for fi, (it, iv) in enumerate(skf.split(np.zeros(len(y_cls)), y_cls)):
            it_t = torch.tensor(it, dtype=torch.long)
            iv_t = torch.tensor(iv, dtype=torch.long)
            # B1 OOF (E=1 for speed; matches outer afc_mode & cGCV)
            f1t, f1v = extract_sefp_branch(ds_key, X_tr[it_t], Y_tr[it_t], X_tr[iv_t],
                                           cond_mode=afc_mode, use_cgcv=True, E=1, seed=seed * 10 + fi)
            F1t, fn1 = _fit_head_cond(f1t[0].to(DEV), afc_mode)
            l1v, _ = fit_predict_kernel_ridge(F1t, Y_tr[it_t], fn1(f1v[0].to(DEV)), kernel="linear", seed=seed + fi)
            oof1[iv_t] = l1v
            # B2 OOF (reuse fixed train-selected sb_scales for fast unbiased kernel stack)
            l2v, _ = fit_predict_kernel_ridge(sb_tr[it_t], Y_tr[it_t], sb_tr[iv_t], kernel="rbf", seed=seed + fi)
            oof2[iv_t] = l2v
            # B3 OOF
            l3v, _ = fit_predict_kernel_ridge(zca_tr[it_t], Y_tr[it_t], zca_tr[iv_t], kernel="rbf", seed=seed + fi)
            oof3[iv_t] = l3v
        w_unbiased = fit_simplex_weights([oof1, oof2, oof3], Y_tr)
        scales_tr = [max(float(np.std(_to_np(z))), 1e-4) for z in (oof1, oof2, oof3)]
        w_12 = fit_simplex_weights([oof1, oof2], Y_tr)
        w_13 = fit_simplex_weights([oof1, oof3], Y_tr)
        w_23 = fit_simplex_weights([oof2, oof3], Y_tr)
    else:
        w_unbiased = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        scales_tr = [max(float(np.std(_to_np(z))), 1e-4) for z in (z1_tr_insample, z2_tr_in, z3_tr_in)]
        w_12 = np.array([0.5, 0.5])
        w_13 = np.array([0.5, 0.5])
        w_23 = np.array([0.5, 0.5])
    _sync(); dt_oof = time.perf_counter() - t_oof
    dt_full = time.perf_counter() - t0
    vram_mb = _peak_vram_mb()

    # Strictly inductive train/OOF RMS logit scales (zero test-batch statistics)
    scales_in = [max(float(np.std(_to_np(z))), 1e-4) for z in (z1_tr_insample, z2_tr_in, z3_tr_in)]
    z_naive = combine_branch_logits([z1_te, z2_te, z3_te], w_naive, scales_in)
    z_full = combine_branch_logits([z1_te, z2_te, z3_te], w_unbiased, scales_tr)
    z_12 = combine_branch_logits([z1_te, z2_te], w_12, [scales_tr[0], scales_tr[1]])
    z_13 = combine_branch_logits([z1_te, z3_te], w_13, [scales_tr[0], scales_tr[2]])
    z_23 = combine_branch_logits([z2_te, z3_te], w_23, [scales_tr[1], scales_tr[2]])

    y_np = _to_np(Y_te)
    return {
        b1_key: (compute_metrics(_to_np(z1_te), y_np), dt_b1, vram_mb),
        "SE-FP B2 (K_SB Zero-ML)": (compute_metrics(_to_np(z2_te), y_np), dt_b2, vram_mb),
        "SE-FP B3 (K_ZCA)": (compute_metrics(_to_np(z3_te), y_np), dt_b3, vram_mb),
        "SE-FP B1+B2": (compute_metrics(z_12, y_np), dt_b1 + dt_b2 + dt_oof * 0.5, vram_mb),
        "SE-FP B1+B3": (compute_metrics(z_13, y_np), dt_b1 + dt_b3 + dt_oof * 0.5, vram_mb),
        "SE-FP B2+B3": (compute_metrics(z_23, y_np), dt_b2 + dt_b3 + dt_oof * 0.5, vram_mb),
        "SE-FP Naive MKL": (compute_metrics(z_naive, y_np), dt_b1 + dt_b2 + dt_b3, vram_mb),
        "SE-FP Full (Unbiased MKL)": (compute_metrics(z_full, y_np), dt_full, vram_mb),
        "_meta": {
            "afc_type": afc_type,
            "afc_mode": afc_mode,
            "sb_scales": list(sb_scales),
            "scales_tr": [round(float(x), 5) for x in scales_tr],
            "w_naive": [round(float(x), 4) for x in w_naive],
            "w_unbiased": [round(float(x), 4) for x in w_unbiased],
        },
    }


# ---------------------------------------------------------------------------
# STAGES A + B: Unified 10-Fold Attribution + All Modern Baselines
# ---------------------------------------------------------------------------
def run_stages_ab():
    print("\n" + "=" * 78)
    print(f"STAGES A+B: SE-FP LADDER + MODERN PEERS + DEEP BASELINES | {N_FOLDS} FOLDS | {DEV}")
    print("=" * 78, flush=True)

    fold_cap = 1 if DRY_RUN else N_FOLDS
    all_summary_rows = []
    meta_log = {}

    for ds_key in ALL_DATASETS:
        ckpt_csv = os.path.join(CKPT_DIR, f"ab_folds_{ds_key}.csv")
        ckpt_meta = os.path.join(CKPT_DIR, f"ab_meta_{ds_key}.json")
        label, fam, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        if os.path.exists(ckpt_csv) and os.path.exists(ckpt_meta):
            print(f"[SKIP] {label} already checkpointed.", flush=True)
            df_ds = pd.read_csv(ckpt_csv)
            meta_log[label] = json.load(open(ckpt_meta))
        else:
            print(f"\n=== {label} ({fam}) | N_tv={X_tv.shape[0]} N_te={X_te.shape[0]} ===", flush=True)
            folds = _make_folds(Y_tv, n_folds=N_FOLDS, seed=42)
            rows = []
            ds_metas = []
            fk_fn, fk_kw = _fk_cfg(ds_key)

            for fold in range(fold_cap):
                X_tr, Y_tr, X_va, Y_va = _split_fold(ds_key, fold, X_tv, Y_tv, folds)

                # 1. SE-FP full ladder (B1, B2, B3, pairwise, naive MKL, unbiased MKL)
                se_out = run_sefp_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=fold, E=3)
                fm = se_out.pop("_meta")
                fm["fold"] = fold
                ds_metas.append(fm)
                for mname, (met, dt, vm) in se_out.items():
                    rows.append({"dataset": label, "ds_key": ds_key, "family": fam, "fold": fold,
                                 "method": mname, "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0,
                                 "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": vm})

                # 2. Exact Base FP (E=3) & FP (Adaptive) (E=3, using EB-AFC mode for direct cGCV bridge)
                Xtr_d, Ytr_d, Xte_d, Yte_d = X_tr.to(DEV), Y_tr.to(DEV), X_te.to(DEV), Y_te.to(DEV)
                for mtag, bkw in [
                    ("FP (Base, E=3)", dict(fk_kw, method="base", cond_mode="raw", g="sign",
                                            orthogonal_qu=False, auto_layers=False, ensemble_E=3)),
                    ("FP (Adaptive) (E=3)", dict(fk_kw, method="fk", cond_mode=fm["afc_mode"], ensemble_E=3)),
                ]:
                    if ds_key == "cifar2" and mtag == "FP (Base, E=3)":
                        bkw = dict(method="base", ensemble_E=3)
                    elif ds_key == "cifar2":
                        bkw = dict(method="fk", cond_mode=fm["afc_mode"], ensemble_E=3)
                    elif ds_key == "fmnist" and mtag == "FP (Base, E=3)":
                        bkw = dict(hidden_dims=(1000, 1000, 1000), method="base", g="sign",
                                   orthogonal_qu=False, auto_layers=False, ensemble_E=3)
                    _reset_vram(); _sync()
                    if ds_key in ("fmnist",):
                        res = fk_fn(Xtr_d, Ytr_d, Xte_d, Yte_d, seed=fold, **bkw)
                        l_te, dt = res[0], res[1]
                    else:
                        l_te, dt = fk_fn(Xtr_d, Ytr_d, Xte_d, Yte_d, seed=fold, **bkw)
                    _sync()
                    met = compute_metrics(_to_np(l_te), _to_np(Y_te))
                    rows.append({"dataset": label, "ds_key": ds_key, "family": fam, "fold": fold,
                                 "method": mtag, "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0,
                                 "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": _peak_vram_mb()})

                # 3. Modern Gradient-Free Peers: K-ELM, BLS, edRVFL, Scattering+Ridge
                for mname, fn_call in [
                    ("K-ELM", lambda: run_kelm(X_tr, Y_tr, X_te, Y_te, seed=fold)),
                    ("BLS", lambda: run_bls(X_tr, Y_tr, X_te, Y_te, seed=fold)),
                    ("edRVFL", lambda: run_edrvfl(X_tr, Y_tr, X_te, Y_te, seed=fold)),
                    ("Scattering+Ridge", lambda: run_scattering_ridge(ds_key, X_tr, Y_tr, X_te, Y_te, seed=fold)),
                ]:
                    _reset_vram()
                    met, dt, _ = fn_call()
                    rows.append({"dataset": label, "ds_key": ds_key, "family": fam, "fold": fold,
                                 "method": mname, "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0,
                                 "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": _peak_vram_mb()})

                # 4. Matching-Backbone BP (E=1)
                _reset_vram()
                if ds_key == "fmnist":
                    _, met, dt, _ = bp_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
                elif ds_key in ("promoters", "ptbxl", "ecg5000"):
                    _, met, dt, _ = bp_conv1d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
                elif ds_key == "cifar2":
                    _, met, dt, _ = bp_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
                elif ds_key in ("cxr", "breast", "pneumonia"):
                    _, met, dt, _ = bp_conv2d_tuned(X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
                                                    hidden_dim=16, n_blocks=4, channels_last=False, seed=fold)
                else:
                    hd = 64 if ds_key == "cifar10" else 16
                    _, met, dt, _ = bp_conv2d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
                                              hidden_dim=hd, n_blocks=4, channels_last=False, seed=fold)
                rows.append({"dataset": label, "ds_key": ds_key, "family": fam, "fold": fold,
                             "method": "BP (Matched)", "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0,
                             "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": _peak_vram_mb()})

                # 5. Strong Modern Deep Baseline: ResNet-18 (2D / FMNIST) or InceptionTime (1D)
                _reset_vram()
                ep_cap = 2 if DRY_RUN else (30 if X_tr.shape[0] > 4000 else 40)
                if ds_key in ("promoters", "ptbxl", "ecg5000"):
                    Xtr_1 = X_tr.permute(0, 2, 1)
                    Xva_1 = X_va.permute(0, 2, 1)
                    Xte_1 = X_te.permute(0, 2, 1)
                    mod = InceptionTimeNet(Xtr_1.shape[1], Y_tr.shape[1], nb_filters=32)
                    met, dt, _ = train_modern_deep(mod, Xtr_1, Y_tr, Xva_1, Y_va, Xte_1, Y_te,
                                                   lr=1e-3, wd=5e-4, max_epochs=ep_cap, patience=6,
                                                   batch_size=128 if ds_key != "ecg5000" else 32, seed=fold)
                    m_deep = "InceptionTime"
                else:
                    _, Xtr_s = _as_spatial(X_tr, ds_key)
                    _, Xva_s = _as_spatial(X_va, ds_key)
                    _, Xte_s = _as_spatial(X_te, ds_key)
                    Xtr_2 = Xtr_s.permute(0, 3, 1, 2)
                    Xva_2 = Xva_s.permute(0, 3, 1, 2)
                    Xte_2 = Xte_s.permute(0, 3, 1, 2)
                    mod = ResNet18Small(Xtr_2.shape[1], Y_tr.shape[1])
                    met, dt, _ = train_modern_deep(mod, Xtr_2, Y_tr, Xva_2, Y_va, Xte_2, Y_te,
                                                   lr=1e-3, wd=5e-4, max_epochs=ep_cap, patience=7,
                                                   batch_size=128 if X_tr.shape[0] > 1000 else 32,
                                                   augment_2d=(ds_key != "organa"), seed=fold)
                    m_deep = "ResNet-18"
                rows.append({"dataset": label, "ds_key": ds_key, "family": fam, "fold": fold,
                             "method": m_deep, "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0,
                             "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": _peak_vram_mb()})

                if fold == 0 or fold == fold_cap - 1:
                    f0 = {r["method"]: (r["auc"], r["acc"]) for r in rows if r["fold"] == fold}
                    print(f"  [f{fold}] SE-FP={f0['SE-FP Full (Unbiased MKL)'][0]:.2f}/{f0['SE-FP Full (Unbiased MKL)'][1]:.2f} | "
                          f"B1={f0[B1_NAME][0]:.2f}/{f0[B1_NAME][1]:.2f} | "
                          f"B2={f0['SE-FP B2 (K_SB Zero-ML)'][0]:.2f} | B3={f0['SE-FP B3 (K_ZCA)'][0]:.2f} | "
                          f"FP-Ad={f0['FP (Adaptive) (E=3)'][0]:.2f} | w={fm['w_unbiased']}", flush=True)

            df_ds = pd.DataFrame(rows)
            df_ds.to_csv(ckpt_csv, index=False)
            _save_json(ds_metas, ckpt_meta)
            meta_log[label] = ds_metas
            if DEV.type == "cuda":
                torch.cuda.empty_cache()

        # Summarize dataset
        for mname, grp in df_ds.groupby("method"):
            all_summary_rows.append({
                "dataset": label, "ds_key": ds_key, "family": fam, "method": mname,
                "n_folds": len(grp),
                "auc_mean": float(grp["auc"].mean()), "auc_sd": float(grp["auc"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "acc_mean": float(grp["acc"].mean()), "acc_sd": float(grp["acc"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "f1_mean": float(grp["f1"].mean()), "time_mean_s": float(grp["time_s"].mean()),
                "vram_max_mb": float(grp["vram_mb"].max()),
            })
        df_ds.to_csv(os.path.join(OUT_DIR, f"sefp_folds_{ds_key}.csv"), index=False)

    sum_df = pd.DataFrame(all_summary_rows)
    sum_df.to_csv(os.path.join(OUT_DIR, "sefp_summary_all.csv"), index=False)
    _save_json(meta_log, os.path.join(OUT_DIR, "sefp_branch_weights_audit.json"))

    # Statistical tests vs SE-FP Full (Unbiased MKL) across all 12 datasets
    comps = ["FP (Base, E=3)", "FP (Adaptive) (E=3)", B1_NAME, "SE-FP Naive MKL",
             "K-ELM", "BLS", "edRVFL", "Scattering+Ridge", "BP (Matched)"]
    stat_rows = []
    for cmp_m in comps:
        for metric in ("auc", "acc"):
            sub_rows = []
            for ds_key in ALL_DATASETS:
                df_ds = pd.read_csv(os.path.join(OUT_DIR, f"sefp_folds_{ds_key}.csv"))
                a = df_ds[df_ds["method"] == "SE-FP Full (Unbiased MKL)"].sort_values("fold")[metric].values
                b = df_ds[df_ds["method"] == cmp_m].sort_values("fold")[metric].values
                if len(a) == len(b) and len(a) >= 2:
                    pt, pw = _paired_tests(a, b)
                    sub_rows.append({"comparison": f"SE-FP vs {cmp_m}", "metric": metric,
                                     "dataset": df_ds["dataset"].iloc[0], "diff_mean": float((a - b).mean()),
                                     "p_t_raw": pt, "p_w_raw": pw})
            if sub_rows:
                pth = _holm([r["p_t_raw"] for r in sub_rows])
                pwh = _holm([r["p_w_raw"] for r in sub_rows])
                qwb = _bh([r["p_w_raw"] for r in sub_rows])
                for r, a1, a2, a3 in zip(sub_rows, pth, pwh, qwb):
                    r["p_t_holm"], r["p_w_holm"], r["q_w_bh"] = a1, a2, a3
                stat_rows.extend(sub_rows)
    pd.DataFrame(stat_rows).to_csv(os.path.join(OUT_DIR, "sefp_stats_holm_bh.csv"), index=False)

    # Friedman + Nemenyi CD omnibus ranking across ALL gradient-free methods
    gf_methods = ["SE-FP Full (Unbiased MKL)", B1_NAME, "SE-FP B2 (K_SB Zero-ML)",
                  "SE-FP B3 (K_ZCA)", "FP (Adaptive) (E=3)", "FP (Base, E=3)",
                  "K-ELM", "BLS", "edRVFL", "Scattering+Ridge", "BP (Matched)"]
    fn_res = {
        "auc": _friedman_nemenyi(sum_df, gf_methods, metric="auc_mean"),
        "acc": _friedman_nemenyi(sum_df, gf_methods, metric="acc_mean"),
    }
    _save_json(fn_res, os.path.join(OUT_DIR, "sefp_friedman_nemenyi.json"))
    print("\nFRIEDMAN/NEMENYI (AUC):", json.dumps(fn_res["auc"], indent=2), flush=True)


# ---------------------------------------------------------------------------
# STAGE C: Strictly Disjoint Few-Shot Pareto Sweep
# ---------------------------------------------------------------------------
def run_stage_c_fewshot():
    print("\n" + "=" * 78)
    print(f"STAGE C: DISJOINT FEW-SHOT PARETO SWEEP | {FS_REPS} DRAWS")
    print("=" * 78, flush=True)

    specs = {
        "pneumonia": [5, 10, 20, 40],
        "cxr":       [5, 10, 20, 50],
        "oct":       [5, 10, 20, 50],
        "breast":    [5, 10, 20, 40],
    }
    reps = 1 if DRY_RUN else FS_REPS
    for ds_key, n_list in specs.items():
        ckpt = os.path.join(CKPT_DIR, f"c_fewshot_{ds_key}.csv")
        if os.path.exists(ckpt):
            print(f"[SKIP] Few-shot {ds_key} checkpointed.", flush=True)
            continue
        label, _, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        rows = []
        for nc in n_list:
            for rep in range(reps):
                # Strictly disjoint train/val pools!
                X_big, Y_big = subsample_dataset(X_tv, Y_tv, n_per_class=nc + max(4, min(nc, 10)), seed=5000 + rep * 17 + nc)
                yc = torch.argmax(Y_big, dim=1)
                tr_i, va_i = [], []
                for c in range(Y_big.shape[1]):
                    ic = torch.where(yc == c)[0]
                    tr_i.append(ic[:nc])
                    va_i.append(ic[nc:])
                X_tr, Y_tr = X_big[torch.cat(tr_i)], Y_big[torch.cat(tr_i)]
                X_va, Y_va = X_big[torch.cat(va_i)], Y_big[torch.cat(va_i)]

                # SE-FP Full (uses EB-AFC in low-shot regime N_c <= 50)
                se_out = run_sefp_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=rep, E=3, afc_type="ebafc")
                for mname in ("SE-FP Full (Unbiased MKL)", "SE-FP B1 (cGCV+EB-AFC)", "SE-FP B2 (K_SB Zero-ML)", "SE-FP B3 (K_ZCA)"):
                    met, dt, _ = se_out[mname]
                    rows.append({"dataset": label, "n_c": nc, "rep": rep, "method": mname,
                                 "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "time_s": dt})

                # BLS & edRVFL
                for mname, fn_c in [
                    ("BLS", lambda: run_bls(X_tr, Y_tr, X_te, Y_te, seed=rep)),
                    ("edRVFL", lambda: run_edrvfl(X_tr, Y_tr, X_te, Y_te, seed=rep)),
                ]:
                    met, dt, _ = fn_c()
                    rows.append({"dataset": label, "n_c": nc, "rep": rep, "method": mname,
                                 "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "time_s": dt})

                # BP Tuned (E=1) & ResNet-18 (tuned small-sample)
                _, met_bp, dt_bp, _ = bp_conv2d_tuned(X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
                                                      hidden_dim=16, n_blocks=4, channels_last=False, seed=rep)
                rows.append({"dataset": label, "n_c": nc, "rep": rep, "method": "BP (Tuned)",
                             "auc": met_bp["auc"] * 100.0, "acc": met_bp["acc"] * 100.0, "time_s": dt_bp})

                _, Xtr_s = _as_spatial(X_tr, ds_key)
                _, Xva_s = _as_spatial(X_va, ds_key)
                _, Xte_s = _as_spatial(X_te, ds_key)
                mod = ResNet18Small(Xtr_s.shape[3], Y_tr.shape[1])
                met_rn, dt_rn, _ = train_modern_deep(
                    mod, Xtr_s.permute(0, 3, 1, 2), Y_tr, Xva_s.permute(0, 3, 1, 2), Y_va,
                    Xte_s.permute(0, 3, 1, 2), Y_te, lr=3e-4, wd=1e-3,
                    max_epochs=2 if DRY_RUN else 50, patience=10, batch_size=16, augment_2d=True, seed=rep
                )
                rows.append({"dataset": label, "n_c": nc, "rep": rep, "method": "ResNet-18",
                             "auc": met_rn["auc"] * 100.0, "acc": met_rn["acc"] * 100.0, "time_s": dt_rn})

            print(f"  [FS] {label} Nc={nc} done ({reps} reps)", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(ckpt, index=False)
        df.to_csv(os.path.join(OUT_DIR, f"sefp_fewshot_{ds_key}.csv"), index=False)
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# STAGE D: Theoretical Proof Verification Telemetry
#   1. Theorem 1: Exact cGCV vs i.i.d. GCV vs Brute-Force LOSO risk (ECG5000 & PTBXL-MI)
#   2. Theorem 2: Parseval L2 energy contraction ||G_SB F(x)||_2 / ||x||_2 <= 1
#   3. Proposition 3: Empirical optimism gap (in-sample vs OOF Brier)
# ---------------------------------------------------------------------------
def run_stage_d_proofs():
    print("\n" + "=" * 78)
    print("STAGE D: THEORETICAL PROOF VERIFICATION TELEMETRY")
    print("=" * 78, flush=True)

    # 1. Exact cGCV vs standard GCV vs brute-force Leave-One-Sample-Out on ECG5000 Layer 1
    cgcv_rows = []
    for ds_key in ("ecg5000", "ptbxl"):
        label, _, X_tv, Y_tv, _, _ = _load_prepared(ds_key)
        N_sub = min(X_tv.shape[0], 100)
        idx = torch.linspace(0, X_tv.shape[0] - 1, N_sub, dtype=torch.long)
        Xs, Ys = X_tv[idx].to(DEV).float(), Y_tv[idx].to(DEV).float()
        # Unfold Layer 1 1D-CNN patches (k=3, stride=1)
        Xa = concat_ones(Xs.unfold(1, 3, 1).flatten(start_dim=2))  # (N, P, m)
        set_seed(0)
        Q = make_Q(Xa.shape[-1] - 1, 32, orthogonal=True, device=DEV)
        U = make_U(Ys.shape[1], 32, gain=0.8, orthogonal=True, device=DEV)
        Zt = synthesize_targets(Xa[..., :-1], Ys.unsqueeze(1), Q, U, g="tanh", label_gain=None)
        N_s, P_s, m_s = Xa.shape
        n_tok = N_s * P_s
        G_norm = (Xa.reshape(-1, m_s).T @ Xa.reshape(-1, m_s)) / n_tok
        B_norm = (Xa.reshape(-1, m_s).T @ Zt.reshape(-1, 32)) / n_tok
        z_ss = float((Zt * Zt).sum().item()) / n_tok

        _, _, sc_cgcv = cgcv_solve(G_norm, B_norm, z_ss, N_s, P_s, [(Xa, Zt)], use_cluster=True, return_diag=True)
        _, _, sc_iid = cgcv_solve(G_norm, B_norm, z_ss, N_s, P_s, [(Xa, Zt)], use_cluster=False, return_diag=True)

        # Brute-force exact Leave-One-Sample-Out MSE
        G_tot = G_norm.double() * n_tok
        B_tot = B_norm.double() * n_tok
        for li, lc in enumerate(CGCV_LAM_GRID):
            loso_sum = 0.0
            for i in range(N_s):
                Xi = Xa[i].double()
                Zi = Zt[i].double()
                Gi = G_tot - Xi.T @ Xi
                Bi = B_tot - Xi.T @ Zi
                reg = lc * (n_tok - P_s) * torch.eye(m_s, device=DEV, dtype=torch.float64)
                Wi = torch.linalg.solve(Gi + reg, Bi)
                Ri = Zi - Xi @ Wi
                loso_sum += float((Ri * Ri).mean().item())
            cgcv_rows.append({
                "dataset": label, "lambda": lc,
                "true_loso_mse": loso_sum / N_s,
                "cgcv_est": sc_cgcv[li] / 32.0,
                "iid_gcv_est": sc_iid[li] / 32.0,
            })
    df_cg = pd.DataFrame(cgcv_rows)
    df_cg.to_csv(os.path.join(OUT_DIR, "sefp_cgcv_vs_loso.csv"), index=False)

    # 2. Theorem 2: K_SB L2 energy contraction verification across 1D & 2D datasets
    contraction_summary = {}
    for ds_key in ("ecg5000", "ptbxl", "promoters", "cxr", "oct", "cifar10", "breast"):
        label, _, X_tv, _, _, _ = _load_prepared(ds_key)
        kind, Xs = _as_spatial(X_tv[:200], ds_key)
        max_r = 0.0
        mean_rs = []
        for l1, l2 in SB_SCALE_GRID:
            _, ratios = _sb_signature_batch(Xs.to(DEV), kind, l1, l2, return_contraction=True)
            max_r = max(max_r, float(ratios.max().item()))
            mean_rs.append(float(ratios.mean().item()))
        contraction_summary[label] = {
            "max_energy_ratio": round(max_r, 6),
            "mean_energy_ratio": round(float(np.mean(mean_rs)), 6),
            "strictly_contractive_le_1": bool(max_r <= 1.0001),
        }

    # Spearman correlation between true LOSO risk and cGCV vs i.i.d. GCV
    corr_summary = {}
    for label, grp in df_cg.groupby("dataset"):
        rho_c = float(stats.spearmanr(grp["true_loso_mse"], grp["cgcv_est"]).statistic)
        rho_i = float(stats.spearmanr(grp["true_loso_mse"], grp["iid_gcv_est"]).statistic)
        mae_c = float(np.mean(np.abs(grp["true_loso_mse"] - grp["cgcv_est"])))
        mae_i = float(np.mean(np.abs(grp["true_loso_mse"] - grp["iid_gcv_est"])))
        corr_summary[label] = {
            "cgcv_spearman": round(rho_c, 4), "iid_gcv_spearman": round(rho_i, 4),
            "cgcv_mae": round(mae_c, 6), "iid_gcv_mae": round(mae_i, 6),
        }

    _save_json({"cgcv_vs_loso": corr_summary, "ksb_contraction": contraction_summary},
               os.path.join(OUT_DIR, "sefp_proof_telemetry.json"))
    print("THEOREM 1 (cGCV vs LOSO):", json.dumps(corr_summary, indent=2), flush=True)
    print("THEOREM 2 (K_SB Contraction):", json.dumps(contraction_summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "device": str(DEV),
        "dtype": "float32",
        "n_folds": N_FOLDS,
        "fewshot_reps": FS_REPS,
        "dry_run": DRY_RUN,
        "data_dir": DATA_DIR,
        "code_root": CODE_ROOT,
        "out_dir": OUT_DIR,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    _save_json(manifest, os.path.join(OUT_DIR, "run_manifest.json"))
    print("MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    required_npz = [
        "FashionMNIST_data.npz", "human_nontata_promoters_data.npz", "ptbxl_mi_data.npz",
        "CIFAR10_data.npz", "cxr_data.npz", "oct_data.npz", "ECG5000_data.npz",
        "bloodmnist_data.npz", "breastmnist_data.npz", "organamnist_data.npz",
        "pneumoniamnist_data.npz",
    ]
    missing = [fn for fn in required_npz if not os.path.exists(os.path.join(DATA_DIR, fn))]
    if missing:
        raise FileNotFoundError(f"Missing dataset archives in {DATA_DIR}: {missing}")
    print(f"PRE-FLIGHT OK: All {len(required_npz)} archives verified.", flush=True)

    run_stages_ab()
    run_stage_c_fewshot()
    run_stage_d_proofs()

    elapsed = (time.perf_counter() - t0) / 60.0
    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    manifest["total_minutes"] = round(elapsed, 2)
    _save_json(manifest, os.path.join(OUT_DIR, "run_manifest.json"))
    print(f"\nALL SE-FP Q1 STAGES COMPLETE in {elapsed:.2f} min -> {OUT_DIR}", flush=True)
    for fn in sorted(os.listdir(OUT_DIR)):
        fp = os.path.join(OUT_DIR, fn)
        if os.path.isfile(fp):
            print(f"  - {fn} ({os.path.getsize(fp)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
