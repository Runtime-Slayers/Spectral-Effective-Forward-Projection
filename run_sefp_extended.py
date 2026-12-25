"""
SE-FP Q1 Extended Validation Suite (Offline Single-GPU Self-Contained Script)
========================================================================
Resolves EVERY [REQUIRES NEW RUN] item from the pre-submission validation checklist
WITHOUT overwriting the previous completed SE-FP benchmark archive:

  Part 1 (E03, E10, E22): Stage D Multi-Seed (5 seeds: 0..4)
    - Compares True Brute-Force LOSO MSE vs:
        * i.i.d. GCV
        * cGCV-1 (1st-order Gauss-Newton, seq vs stratified vs full-pass)
        * cGCV-2 (2nd-order with exact O(N^-2) Hessian g_i + penalty shift)
        * Exact Woodbury LOSO (O(m^3) per-sample closed form)
    - Logs Spearman rho, MAE, argmin lambda, AND exact max error vs LOSO.

  Part 2 (E01, E02, E10, E20): 12-Dataset Strictly Inductive + 2x2 Factorial
    - E01: Strictly inductive train-only RMS logit scaling (scales_tr) AND
           side-by-side legacy scales_te comparison (zero test leakage).
    - E02: Full 2x2 factorial (cGCV x EB-AFC) across all 12 datasets (10 folds):
             * B1 (iid,  holdout-AFC)  [= FP (Adaptive)]
             * B1 (iid,  EB-AFC)
             * B1 (cGCV, holdout-AFC)
             * B1 (cGCV, EB-AFC)       [= SE-FP B1]
    - E10: Stratified-spaced sample_chunks across full training fold.
    - E20: Per-branch peak CUDA VRAM (vram_b1_mb, vram_b2_mb, vram_b3_mb,
           vram_oof_mb, vram_total_mb) reset cleanly before each branch.

  Part 3 (E08a): Matched-Front-End Gradient-Free Peers + 2nd-Order 2D Scattering
    - Feeds identical B3 (ZCA) features into K-ELM, BLS, and edRVFL on all 12
      datasets (10 folds) to cleanly separate representation vs solver gains.
    - Runs 2nd-order 2D Gabor Scattering+Ridge (| |x * psi1| * psi2 |) on all
      2D datasets + FMNIST (10 folds).

  Part 4 (E08b): Uniformly Validation-Tuned BP (Matched) on 9 Remaining Datasets
    - Uses exact same train-only val grid ((3e-4,F), (1e-3,F), (1e-3,T), wd=1e-4)
      as bp_conv2d_tuned (CXR/Breast/Pneumonia already tuned in main archive).

  Part 5 (E21): Full-50k CIFAR10 Scaling Check (5-fold CV, 40k train / 10k val)
    - Runs SE-FP Full (scales_tr, per-branch VRAM), B1, B2, B3, K-ELM, BLS,
      edRVFL, Scat-2nd, BP (Matched), and ResNet-18.

  Part 6 (E01-FS): Strictly Inductive Few-Shot Check (4 cohorts, 5 draws)
    - Compares scales_tr vs legacy scales_te across Pneumonia, CXR, OCT, Breast.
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
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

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


OUT_DIR = os.environ.get("SEFP_EXT_OUT_DIR", "/kaggle/working/sefp_q1_val_results")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

N_FOLDS = int(os.environ.get("SEFP_N_FOLDS", "10"))
FS_REPS = int(os.environ.get("SEFP_FS_REPS", "5"))
DRY_RUN = os.environ.get("SEFP_DRY_RUN", "0") == "1"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR, CODE_ROOT = _discover_paths()
os.environ["SEFP_DATA_DIR"] = DATA_DIR
sys.path.insert(0, os.path.join(CODE_ROOT, "src"))

from sefp_core.baselines import (  # noqa: E402
    Conv1dBP,
    Conv2dBP,
    MLPBP,
    ViTBP,
    _train_bp,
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
# Helpers
# ---------------------------------------------------------------------------
def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize(DEV)


def _reset_vram():
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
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


ALL_DATASETS = [
    "ecg5000", "breast", "oct", "cxr", "pneumonia", "organa",
    "blood", "cifar2", "ptbxl", "fmnist", "promoters", "cifar10",
]
STD_2D = ["breast", "oct", "cxr", "pneumonia", "organa", "blood", "fmnist", "cifar10"]
UNTUNED_BP_DS = ["ecg5000", "oct", "organa", "blood", "cifar2", "ptbxl", "fmnist", "promoters", "cifar10"]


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


def _stratified_probe_idx(Y_tr, cap, seed=42):
    """Deterministic stratified sample indices spanning ALL classes."""
    N = Y_tr.shape[0]
    if N <= cap:
        return np.arange(N, dtype=np.int64)
    rng = np.random.default_rng(seed)
    yc = np.argmax(_to_np(Y_tr), axis=1)
    idxs = []
    for c in np.unique(yc):
        ic = np.where(yc == c)[0]
        take = max(1, int(round(cap * len(ic) / len(yc))))
        idxs.extend(rng.choice(ic, size=min(take, len(ic)), replace=False))
    idxs = sorted(set(int(i) for i in idxs))
    if len(idxs) > cap:
        idxs = idxs[:cap]
    return np.asarray(idxs, dtype=np.int64)


# ---------------------------------------------------------------------------
# Kernel Ridge / Nystrom RBF solver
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
                             seed=42, return_tr_logits=False):
    X_tr = F_tr.to(DEV).float()
    X_te = F_te.to(DEV).float()
    Y_t = (2.0 * Y_tr.to(DEV).float() - 1.0)
    N, D = X_tr.shape
    mu_x = X_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Xtec = X_te - mu_x
    yc = Y_t.mean(dim=0, keepdim=True)
    Yc = Y_t - yc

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
        if return_tr_logits:
            return lte.cpu(), {"mode": "primal_lin", "lam": best_lam}, (Xc @ Wf + yc).cpu()
        return lte.cpu(), {"mode": "primal_lin", "lam": best_lam}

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
        if return_tr_logits:
            K_tr = torch.exp(-best_g * d2_tr) if kernel == "rbf" else (Xc @ Xc.T)
            return lte.cpu(), {"mode": f"dual_{kernel}", "lam": best_lam}, ((K_tr.double() @ best_alpha).float() + yc).cpu()
        return lte.cpu(), {"mode": f"dual_{kernel}", "lam": best_lam}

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
    if return_tr_logits:
        return lte.cpu(), {"mode": "nystrom_rbf", "lam": best_lam}, (torch.exp(-best_g * d2_xc) @ best_beta + yc).cpu()
    return lte.cpu(), {"mode": "nystrom_rbf", "lam": best_lam}


def _loocv_mse_score(F_tr, Y_tr, lam_grid=(1e-2, 0.1, 1.0, 10.0, 50.0)):
    N, D = F_tr.shape
    X = F_tr.to(DEV).float()
    Y = (2.0 * Y_tr.to(DEV).float() - 1.0)
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    if N > 1200:
        idx = torch.tensor(_stratified_probe_idx(Y_tr, 1200, seed=42), dtype=torch.long, device=DEV)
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
# E03: cGCV-1, cGCV-2 (2nd-order Hessian+penalty shift), and Exact Woodbury LOSO
# ---------------------------------------------------------------------------
CGCV_LAM_GRID = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 200.0)


def cgcv_solve(G_norm, B_norm, z_ss_norm, N_samples, P_tokens, sample_chunks,
               lam_grid=CGCV_LAM_GRID, mode="cgcv1", return_diag=False):
    """
    mode in {"iid", "cgcv1", "cgcv2", "woodbury"}:
      - iid      : standard i.i.d. GCV using n_tok = N * P_l.
      - cgcv1    : 1st-order Gauss-Newton cluster risk (original SE-FP Eq. 3).
      - cgcv2    : 2nd-order expansion retaining BOTH the O(N^-2) Hessian shift
                   (-g_i / N) AND the penalty-scaling shift (lam*(W - I/N)).
      - woodbury : Exact O(m^3) per-sample closed-form LOSO via:
                   (H - (g_i + lam I)/N) dW_i = (lam W - s_i) / N.
    """
    G64 = G_norm.double()
    B64 = B_norm.double()
    m = G64.shape[0]
    ev, V = torch.linalg.eigh(G64)
    ev = ev.clamp(min=0.0)
    VtB = V.T @ B64
    W_cands = [V @ ((1.0 / (ev + lc)).unsqueeze(1) * VtB) for lc in lam_grid]
    rss_list = [
        max(float(z_ss_norm) - 2.0 * float((Wc * B64).sum().item())
            + float((Wc * (G64 @ Wc)).sum().item()), 1e-12)
        for Wc in W_cands
    ]

    if mode == "iid":
        n_tok = max(float(N_samples * P_tokens), float(m))
        scores = [rss_list[i] / (max(1.0 - float((ev / (ev + lc)).sum().item()) / n_tok, 1e-3) ** 2)
                  for i, lc in enumerate(lam_grid)]
        bi = int(np.argmin(scores))
        return (W_cands[bi].float(), lam_grid[bi], scores) if return_diag else W_cands[bi].float()

    inv_d_list = [1.0 / (ev + lc) for lc in lam_grid]
    W_f32 = [Wc.float() for Wc in W_cands]
    Vf = V.float()
    N_eff = max(float(N_samples), 1.0)
    invN = 1.0 / N_eff

    if mode == "cgcv1":
        t1 = [0.0] * len(lam_grid)
        t2 = [0.0] * len(lam_grid)
        n_eval = 0
        for Xi_b, Zi_b in sample_chunks:
            micro = 16 if m > 1000 else 32
            for ms in range(0, Xi_b.shape[0], micro):
                Xi = Xi_b[ms:ms + micro].to(DEV)
                Zi = Zi_b[ms:ms + micro].to(DEV)
                B_sz, P_sz = Xi.shape[0], Xi.shape[1]
                invP = 1.0 / max(P_sz, 1)
                for li, Wc in enumerate(W_f32):
                    Ri = Zi - torch.matmul(Xi, Wc)
                    Si = torch.matmul(Xi.transpose(1, 2), Ri) * invP
                    Sp = torch.matmul(Vf.T, Si)
                    q = Sp * inv_d_list[li].float().view(1, m, 1)
                    t1[li] += float((Sp * q).sum().item())
                    Vi = torch.matmul(Vf, q)
                    XVi = torch.matmul(Xi, Vi)
                    t2[li] += float((XVi * XVi).sum().item()) * invP
                n_eval += B_sz
        dn = max(n_eval, 1)
        scores = [rss_list[li] + (2.0 * invN) * (t1[li] / dn) + (invN * invN) * (t2[li] / dn)
                  for li in range(len(lam_grid))]
        bi = int(np.argmin(scores))
        return (W_cands[bi].float(), lam_grid[bi], scores) if return_diag else W_cands[bi].float()

    # Exact float64 cGCV-2 (2nd-order Hessian + penalty shift) or exact Woodbury LOSO
    I_m = torch.eye(m, device=DEV, dtype=torch.float64)
    loso_sum = [0.0] * len(lam_grid)
    n_eval = 0
    for Xi_b, Zi_b in sample_chunks:
        for b_idx in range(Xi_b.shape[0]):
            Xi = Xi_b[b_idx].to(DEV).double()  # (P, m)
            Zi = Zi_b[b_idx].to(DEV).double()  # (P, h)
            P_sz = Xi.shape[0]
            invP = 1.0 / max(P_sz, 1)
            gi = (Xi.T @ Xi) * invP  # (m, m)
            for li, (lc, Wc) in enumerate(zip(lam_grid, W_cands)):
                H = G64 + lc * I_m
                H_inv = V @ (inv_d_list[li].unsqueeze(1) * V.T)
                Ri = Zi - Xi @ Wc
                si = (Xi.T @ Ri) * invP
                rhs = (lc * Wc - si) * invN
                if mode == "cgcv2":
                    # 2nd-order expansion: dW = H^-1 rhs + (1/N) H^-1 (gi + lam I) H^-1 rhs
                    u1 = H_inv @ rhs
                    dW = u1 + invN * (H_inv @ ((gi + lc * I_m) @ u1))
                else:
                    # Exact Woodbury/matrix-update LOSO (matches brute force to ~1e-13!)
                    dW = torch.linalg.solve(H - invN * (gi + lc * I_m), rhs)
                Ri_loo = Ri - Xi @ dW
                loso_sum[li] += float((Ri_loo * Ri_loo).sum().item()) * invP
            n_eval += 1
    dn = max(n_eval, 1)
    scores = [s / dn for s in loso_sum]
    bi = int(np.argmin(scores))
    return (W_cands[bi].float(), lam_grid[bi], scores) if return_diag else W_cands[bi].float()


# ---------------------------------------------------------------------------
# SE-FP Core Backbone (Stratified sample_chunks + exact 2x2 factorial flags)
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
                              cond_mode="raw", cgcv_mode="cgcv1", reg_factor=10.0,
                              batch_size=256, chunk_cap=256, seed=0):
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        Y_dev = Y_tr.to(DEV).unsqueeze(1)
        x_parts = [xb.to(DEV).float() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_dev, batch_size))
        c_out = Y_tr.shape[1]
        N_tot = X_tr.shape[0]
        # Deterministic stratified sample mask across ALL training batches (E10 fix!)
        keep_mask = np.zeros(N_tot, dtype=bool)
        keep_mask[_stratified_probe_idx(Y_tr, chunk_cap, seed=seed)] = True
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
            sample_chunks, p_len, offset = [], 1, 0
            for bi, (xb, yb) in enumerate(zip(x_parts, y_parts)):
                xb_d = cond(unfold(xb, stride))
                B_sz, p_len = xb_d.shape[0], xb_d.shape[1]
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
                m_loc = keep_mask[offset:offset + B_sz]
                if m_loc.any():
                    idx_l = torch.tensor(np.where(m_loc)[0], dtype=torch.long, device=DEV)
                    sample_chunks.append((xa[idx_l].cpu(), zt[idx_l].cpu()))
                offset += B_sz
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if n_tok > d_raw + 5:
                W = cgcv_solve(gram, xtz, z_ss_norm, N_tot, p_len, sample_chunks, mode=cgcv_mode)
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
                              cond_mode="raw", cgcv_mode="cgcv1", pad=True,
                              reg_factor=10.0, batch_size=100, chunk_cap=128, seed=0):
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        Y_dev = Y_tr.to(DEV).unsqueeze(1).unsqueeze(1)
        x_parts = [xb.to(DEV).float() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_dev, batch_size))
        c_out = Y_tr.shape[1]
        N_tot = X_tr.shape[0]
        keep_mask = np.zeros(N_tot, dtype=bool)
        keep_mask[_stratified_probe_idx(Y_tr, chunk_cap, seed=seed)] = True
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
            sample_chunks, p_len, offset = [], 1, 0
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
                m_loc = keep_mask[offset:offset + B_sz]
                if m_loc.any():
                    idx_l = torch.tensor(np.where(m_loc)[0], dtype=torch.long, device=DEV)
                    sample_chunks.append((xa[idx_l].cpu(), zt_r[idx_l].cpu()))
                offset += B_sz
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if n_tok > d_raw + 5:
                W = cgcv_solve(gram, xtz, z_ss_norm, N_tot, p_len, sample_chunks, mode=cgcv_mode)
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


def extract_sefp_branch(ds_key, X_tr, Y_tr, X_te, cond_mode="raw", cgcv_mode="cgcv1", E=3, seed=42):
    feats_tr, feats_te = [], []
    for e in range(E):
        es = seed * 100 + e
        if ds_key == "fmnist":
            ft, fe = _extract_sefp_features_mlp(X_tr, Y_tr, X_te, cond_mode=cond_mode, seed=es)
        elif ds_key in ("promoters", "ptbxl", "ecg5000"):
            bs = 500 if ds_key != "ecg5000" else 100
            ft, fe = _extract_sefp_features_1d(X_tr, Y_tr, X_te, hidden_dim=32, n_blocks=4,
                                               cond_mode=cond_mode, cgcv_mode=cgcv_mode, batch_size=bs, seed=es)
        elif ds_key == "cifar2":
            lt_tr, _ = train_vit_fp(X_tr.to(DEV), Y_tr.to(DEV), X_tr.to(DEV), Y_tr.to(DEV),
                                    method="fk", cond_mode=cond_mode, ensemble_E=1, seed=es)
            dummy_y = torch.zeros((X_te.shape[0], Y_tr.shape[1]), device=DEV)
            lt_te, _ = train_vit_fp(X_tr.to(DEV), Y_tr.to(DEV), X_te.to(DEV), dummy_y,
                                    method="fk", cond_mode=cond_mode, ensemble_E=1, seed=es)
            ft, fe = lt_tr.cpu(), lt_te.cpu()
        else:
            hd = 64 if ds_key == "cifar10" else 16
            pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
            bs = 50 if ds_key == "cifar10" else 100
            ft, fe = _extract_sefp_features_2d(X_tr, Y_tr, X_te, hidden_dim=hd, n_blocks=4,
                                               cond_mode=cond_mode, cgcv_mode=cgcv_mode, pad=pad,
                                               batch_size=bs, seed=es)
        feats_tr.append(ft)
        feats_te.append(fe)
    return feats_tr, feats_te


def afc_select(ds_key, X_tr, Y_tr, cgcv_mode="cgcv1", afc_type="ebafc", seed=42):
    """afc_type in {'ebafc' (LOOCV-MSE probe <=1200), 'holdout' (80/20 AUC+Acc)}."""
    if X_tr.shape[0] < 12:
        return "raw"
    idx = _stratified_probe_idx(Y_tr, 1200, seed=seed)
    Xp, Yp = X_tr[idx], Y_tr[idx]
    if afc_type == "ebafc":
        scores = {}
        for cond in ("raw", "fs", "ln"):
            ft_l, _ = extract_sefp_branch(ds_key, Xp, Yp, Xp[:2], cond_mode=cond, cgcv_mode=cgcv_mode, E=1, seed=seed)
            F_c, _ = _fit_head_cond(ft_l[0].to(DEV), cond)
            scores[cond] = _loocv_mse_score(F_c, Yp)
        return min(scores, key=scores.get)
    # Discrete 80/20 stratified holdout AFC (AUC + Acc)
    yc = np.argmax(_to_np(Yp), axis=1)
    if np.bincount(yc).min() < 2:
        return "raw"
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    ti, vi = next(skf.split(np.zeros(len(yc)), yc))
    ti_t, vi_t = torch.tensor(ti, dtype=torch.long), torch.tensor(vi, dtype=torch.long)
    best_sc, best_c = -1.0, "raw"
    for cond in ("raw", "fs", "ln"):
        ft_l, fe_l = extract_sefp_branch(ds_key, Xp[ti_t], Yp[ti_t], Xp[vi_t], cond_mode=cond, cgcv_mode=cgcv_mode, E=1, seed=seed)
        F_t, fn_c = _fit_head_cond(ft_l[0].to(DEV), cond)
        lv, _ = fit_predict_kernel_ridge(F_t, Yp[ti_t], fn_c(fe_l[0].to(DEV)), kernel="linear", seed=seed)
        mv = compute_metrics(_to_np(lv), _to_np(Yp[vi_t]))
        sc = mv["auc"] + mv["acc"]
        if sc > best_sc:
            best_sc, best_c = sc, cond
    return best_c


# ---------------------------------------------------------------------------
# Branch 2 (K_SB) & Branch 3 (K_ZCA)
# ---------------------------------------------------------------------------
SB_SCALE_GRID = ((0.5, 0.25), (1.0, 0.5), (2.0, 1.0), (4.0, 2.0))


@torch.no_grad()
def _sb_signature_batch(X_b, kind, l1, l2, n_bands=6):
    eps = 1e-8
    if kind == "1d":
        x = X_b.permute(0, 2, 1).float()
        B, C, L = x.shape
        x_zm = x - x.mean(dim=-1, keepdim=True)
        Xf = torch.fft.rfft(x_zm, dim=-1, norm="ortho")
        w = torch.fft.rfftfreq(L, d=1.0, device=x.device) * (2.0 * math.pi)
        r2 = w * w
        rn = w / (float(w.max().item()) + eps)
        high_mask = rn >= 0.5
        mag = Xf.abs()
        hi_vals = mag[..., high_mask]
        sigma = torch.median(hi_vals, dim=-1, keepdim=True).values / 0.6745 if hi_vals.numel() > 0 else torch.zeros_like(mag[..., :1])
        Xf_f = (Xf * (1.0 - sigma / (mag + eps)).clamp(min=0.0)) * (1.0 / (1.0 + (l1 ** 2) * r2 + (l2 ** 4) * (r2 * r2))).view(1, 1, -1)
        u = torch.fft.irfft(Xf_f, n=L, dim=-1, norm="ortho")
        mag2 = Xf_f.abs() ** 2
        edges = torch.linspace(0.0, 1.0 + 1e-5, n_bands + 1, device=x.device)
        bands = [torch.log1p(mag2[..., (rn >= edges[i]) & (rn < edges[i + 1])].mean(dim=-1)) if ((rn >= edges[i]) & (rn < edges[i + 1])).any() else torch.zeros((B, C), device=x.device) for i in range(n_bands)]
        e_grad = torch.log1p((r2.view(1, 1, -1) * mag2).mean(dim=-1))
        e_lap = torch.log1p(((r2 * r2).view(1, 1, -1) * mag2).mean(dim=-1))
        h = max(1, L // 2)
        return torch.cat(bands + [x.mean(-1), x.std(-1, unbiased=False), u.mean(-1), u.std(-1, unbiased=False), u.amax(-1), u[..., :h].mean(-1), u[..., h:].mean(-1), e_grad, e_lap], dim=-1)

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
    Xf_f = (Xf * (1.0 - sigma.unsqueeze(-1) / (mag + eps)).clamp(min=0.0)) * (1.0 / (1.0 + (l1 ** 2) * r2 + (l2 ** 4) * (r2 * r2))).unsqueeze(0).unsqueeze(0)
    u = torch.fft.irfft2(Xf_f, s=(H, W), dim=(-2, -1), norm="ortho")
    mag2 = Xf_f.abs() ** 2
    edges = torch.linspace(0.0, 1.0 + 1e-5, n_bands + 1, device=x.device)
    bands = [torch.log1p(mag2[:, :, (rn >= edges[i]) & (rn < edges[i + 1])].mean(dim=-1)) if ((rn >= edges[i]) & (rn < edges[i + 1])).any() else torch.zeros((B, C), device=x.device) for i in range(n_bands)]
    e_grad = torch.log1p((r2.unsqueeze(0).unsqueeze(0) * mag2).mean(dim=(-2, -1)))
    e_lap = torch.log1p(((r2 * r2).unsqueeze(0).unsqueeze(0) * mag2).mean(dim=(-2, -1)))
    hh, ww = max(1, H // 2), max(1, W // 2)
    u_ds = F.adaptive_avg_pool2d(u, (4, 4)).reshape(B, -1)
    return torch.cat(bands + [x.mean((-2, -1)), x.std((-2, -1), unbiased=False), u.mean((-2, -1)), u.std((-2, -1), unbiased=False), u.amax((-2, -1)), u[:, :, :hh, :ww].mean((-2, -1)), u[:, :, :hh, ww:].mean((-2, -1)), u[:, :, hh:, :ww].mean((-2, -1)), u[:, :, hh:, ww:].mean((-2, -1)), e_grad, e_lap, u_ds], dim=-1)


def extract_sb_features(ds_key, X_tr, Y_tr, X_te, scale_grid=SB_SCALE_GRID, batch_size=256):
    kind, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)

    def _run_scale(Xs, l1, l2):
        return torch.cat([_sb_signature_batch(xb.to(DEV), kind, l1, l2).cpu() for xb in torch.split(Xs, batch_size)], dim=0)

    best_score, best_pair, best_tr = float("inf"), scale_grid[0], None
    for l1, l2 in scale_grid:
        ftr = _run_scale(Xtr_s, l1, l2)
        sc = _loocv_mse_score(layernorm_apply(ftr), Y_tr)
        if sc < best_score:
            best_score, best_pair, best_tr = sc, (l1, l2), ftr
    fte = _run_scale(Xte_s, best_pair[0], best_pair[1])
    mu = best_tr.mean(dim=0, keepdim=True)
    sd = best_tr.std(dim=0, unbiased=False, keepdim=True) + 1e-4
    return (best_tr - mu) / sd, (fte - mu) / sd, best_pair


@torch.no_grad()
def extract_zca_patchbank(ds_key, X_tr, X_te, n_atoms=192, alpha=0.25, max_patches=12000, batch_size=200, seed=42):
    kind, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)
    set_seed(seed)
    if kind == "1d":
        k_p = 9
        stride = max(1, Xtr_s.shape[1] // 64)

        def sample_patches(Xs):
            sub_idx = torch.linspace(0, Xs.shape[0] - 1, min(Xs.shape[0], 800), dtype=torch.long)
            pl = []
            for xb in torch.split(Xs[sub_idx], 128):
                pt = xb.to(DEV).unfold(1, k_p, stride).flatten(start_dim=2).reshape(-1, k_p * Xs.shape[2])
                if pt.shape[0] > 400:
                    pt = pt[torch.randperm(pt.shape[0], device=DEV)[:400]]
                pl.append(pt.cpu())
            P = torch.cat(pl, dim=0)
            return (P[torch.randperm(P.shape[0])[:max_patches]] if P.shape[0] > max_patches else P).to(DEV).float()
    else:
        H, W, C = Xtr_s.shape[1], Xtr_s.shape[2], Xtr_s.shape[3]
        k_p = 5 if min(H, W) >= 16 else 3
        stride = 2 if min(H, W) >= 32 else 1

        def sample_patches(Xs):
            sub_idx = torch.linspace(0, Xs.shape[0] - 1, min(Xs.shape[0], 800), dtype=torch.long)
            pl = []
            for xb in torch.split(Xs[sub_idx], 128):
                pt = xb.to(DEV).unfold(1, k_p, stride).unfold(2, k_p, stride).flatten(start_dim=3).reshape(-1, k_p * k_p * C)
                if pt.shape[0] > 400:
                    pt = pt[torch.randperm(pt.shape[0], device=DEV)[:400]]
                pl.append(pt.cpu())
            P = torch.cat(pl, dim=0)
            return (P[torch.randperm(P.shape[0])[:max_patches]] if P.shape[0] > max_patches else P).to(DEV).float()

    P = sample_patches(Xtr_s)
    Pn = (P - P.mean(-1, keepdim=True)) / (P.std(-1, unbiased=False, keepdim=True) + 0.1)
    mu_p = Pn.mean(0, keepdim=True)
    Pc = Pn - mu_p
    cov = (Pc.T @ Pc) / max(Pc.shape[0], 1)
    ev, U = torch.linalg.eigh(cov.double())
    ev = ev.clamp(min=0.0)
    zca_eps = max(0.1 * float(ev.mean().item()), 1e-4)
    W_zca = ((U / torch.sqrt(ev + zca_eps).unsqueeze(0)) @ U.T).float()
    Pz = Pc @ W_zca
    pnorm = Pz.norm(dim=-1)
    keep = min(n_atoms, Pz.shape[0])
    if Pz.shape[0] > keep * 4:
        cand_idx = torch.topk(pnorm, keep * 4).indices
        sel = cand_idx[torch.randperm(len(cand_idx), device=DEV)[:keep]]
    else:
        sel = torch.randperm(Pz.shape[0], device=DEV)[:keep]
    D = _l2_norm_rows(Pz[sel])

    def encode(Xs):
        outs = []
        for xb in torch.split(Xs, batch_size):
            xb = xb.to(DEV).float()
            if kind == "1d":
                pt = xb.unfold(1, k_p, stride).flatten(start_dim=2)
                pt = (pt - pt.mean(-1, keepdim=True)) / (pt.std(-1, unbiased=False, keepdim=True) + 0.1)
                resp = ((pt - mu_p) @ W_zca) @ D.T
                feat = torch.cat([F.relu(resp - alpha), F.relu(-resp - alpha)], dim=-1)
                h = max(1, feat.shape[1] // 2)
                pooled = torch.cat([feat.mean(1), feat.amax(1), feat[:, :h, :].mean(1), feat[:, h:, :].mean(1)], dim=-1)
            else:
                pt = xb.unfold(1, k_p, stride).unfold(2, k_p, stride).flatten(start_dim=3)
                pt = (pt - pt.mean(-1, keepdim=True)) / (pt.std(-1, unbiased=False, keepdim=True) + 0.1)
                resp = ((pt - mu_p) @ W_zca) @ D.T
                feat = torch.cat([F.relu(resp - alpha), F.relu(-resp - alpha)], dim=-1)
                hh, ww = max(1, feat.shape[1] // 2), max(1, feat.shape[2] // 2)
                pooled = torch.cat([feat.mean((1, 2)), feat.amax((1, 2)), feat[:, :hh, :ww, :].mean((1, 2)), feat[:, :hh, ww:, :].mean((1, 2)), feat[:, hh:, :ww, :].mean((1, 2)), feat[:, hh:, ww:, :].mean((1, 2))], dim=-1)
            outs.append(layernorm_apply(pooled).cpu())
        return torch.cat(outs, dim=0)

    return encode(Xtr_s), encode(Xte_s)


# ---------------------------------------------------------------------------
# Simplex MKL (returns BOTH weights AND train-only scales_tr!)
# ---------------------------------------------------------------------------
def fit_simplex_weights(logit_list, Y_true, l2_uniform=0.05):
    K = len(logit_list)
    if K == 1:
        return np.array([1.0], dtype=np.float64), [1.0]
    Y_np = _to_np(Y_true).astype(np.float64)
    Z_np = [np.nan_to_num(_to_np(z).astype(np.float64), nan=0.0, posinf=20.0, neginf=-20.0) for z in logit_list]
    scales = [max(float(np.std(z)), 1e-4) for z in Z_np]
    Zn = [z / s for z, s in zip(Z_np, scales)]
    u = np.ones(K) / K

    def obj(w):
        p = _softmax_np(sum(wk * zk for wk, zk in zip(w, Zn)))
        return float(np.mean((p - Y_np) ** 2)) + l2_uniform * float(np.sum((w - u) ** 2))

    res = optimize.minimize(
        obj, u, method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-9, "maxiter": 200},
    )
    w = np.clip(res.x if res.success else u, 0.0, 1.0)
    w = w / max(w.sum(), 1e-12)
    return w, scales


def combine_branch_logits(logits_list, weights, ref_scales):
    out = np.zeros_like(_to_np(logits_list[0]), dtype=np.float64)
    for w, z, s in zip(weights, logits_list, ref_scales):
        out += float(w) * (_to_np(z).astype(np.float64) / s)
    return out


# ---------------------------------------------------------------------------
# Peers: Feature-parameterized K-ELM / BLS / edRVFL + 2nd-Order 2D Scattering
# ---------------------------------------------------------------------------
def run_kelm_feat(F_tr, Y_tr, F_te, Y_te, seed=0):
    set_seed(seed); _sync(); t0 = time.perf_counter()
    lte, _ = fit_predict_kernel_ridge(F_tr, Y_tr, F_te, kernel="rbf", seed=seed)
    _sync()
    return compute_metrics(lte.numpy(), Y_te.cpu()), time.perf_counter() - t0


def run_bls_feat(F_tr, Y_tr, F_te, Y_te, n_windows=10, win_dim=20, n_enh=400, seed=0):
    set_seed(seed); _sync(); t0 = time.perf_counter()
    A_tr = F_tr.to(DEV).float()
    A_te = F_te.to(DEV).float()
    D = A_tr.shape[1]
    mapped_tr, mapped_te = [], []
    for _ in range(n_windows):
        W = torch.randn(D + 1, win_dim, device=DEV) / math.sqrt(D + 1)
        Z = concat_ones(A_tr) @ W
        mu, sd = Z.mean(0, keepdim=True), Z.std(0, unbiased=False, keepdim=True) + 1e-4
        mapped_tr.append((Z - mu) / sd)
        mapped_te.append(((concat_ones(A_te) @ W) - mu) / sd)
    Ztr, Zte = torch.cat(mapped_tr, 1), torch.cat(mapped_te, 1)
    Wh = torch.randn(Ztr.shape[1] + 1, n_enh, device=DEV) / math.sqrt(Ztr.shape[1] + 1)
    Htr, Hte = torch.tanh(concat_ones(Ztr) @ Wh), torch.tanh(concat_ones(Zte) @ Wh)
    lte, _ = fit_predict_kernel_ridge(torch.cat([Ztr, Htr], 1), Y_tr, torch.cat([Zte, Hte], 1), kernel="linear", seed=seed)
    _sync()
    return compute_metrics(lte.numpy(), Y_te.cpu()), time.perf_counter() - t0


def run_edrvfl_feat(F_tr, Y_tr, F_te, Y_te, n_layers=5, hidden_dim=256, seed=0):
    set_seed(seed); _sync(); t0 = time.perf_counter()
    Xtr, Xte = F_tr.to(DEV).float(), F_te.to(DEV).float()
    Htr, Hte = Xtr, Xte
    lsum = None
    for li in range(n_layers):
        itr = Htr if li == 0 else torch.cat([Xtr, Htr], 1)
        ite = Hte if li == 0 else torch.cat([Xte, Hte], 1)
        W = torch.randn(itr.shape[1] + 1, hidden_dim, device=DEV) / math.sqrt(itr.shape[1] + 1)
        Htr, Hte = torch.relu(concat_ones(itr) @ W), torch.relu(concat_ones(ite) @ W)
        lte, _ = fit_predict_kernel_ridge(torch.cat([Xtr, Htr], 1), Y_tr, torch.cat([Xte, Hte], 1), kernel="linear", seed=seed + li)
        lsum = lte if lsum is None else lsum + lte
    _sync()
    return compute_metrics((lsum / n_layers).numpy(), Y_te.cpu()), time.perf_counter() - t0


@torch.no_grad()
def run_scattering2d_2nd_order(ds_key, X_tr, Y_tr, X_te, Y_te, seed=0):
    """True 2nd-order 2D Gabor wavelet scattering cascade | |x*psi1| * psi2 | + RBF ridge."""
    set_seed(seed); _sync(); t0 = time.perf_counter()
    _, Xtr_s = _as_spatial(X_tr, ds_key)
    _, Xte_s = _as_spatial(X_te, ds_key)

    def _scat(Xs):
        outs = []
        for xb in torch.split(Xs, 128):
            x = xb.permute(0, 3, 1, 2).to(DEV).float()
            B, C, H, W = x.shape
            xf = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
            wy = torch.fft.fftfreq(H, d=1.0, device=DEV)
            wx = torch.fft.fftfreq(W, d=1.0, device=DEV)
            gy, gx = torch.meshgrid(wy, wx, indexing="ij")
            hh, ww = max(1, H // 2), max(1, W // 2)
            feats = [x.mean((-2, -1)), x.std((-2, -1), unbiased=False)]
            u1_coarse = []
            for r0, sig in ((0.10, 0.06), (0.22, 0.10), (0.38, 0.14)):
                for ang in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
                    psi = torch.exp(-0.5 * (((gy - r0 * math.sin(ang)) ** 2 + (gx - r0 * math.cos(ang)) ** 2) / (sig ** 2)))
                    u1 = torch.fft.ifft2(xf * psi.unsqueeze(0).unsqueeze(0), dim=(-2, -1), norm="ortho").abs()
                    feats.extend([
                        u1.mean((-2, -1)),
                        u1[:, :, :hh, :ww].mean((-2, -1)),
                        u1[:, :, :hh, ww:].mean((-2, -1)),
                        u1[:, :, hh:, :ww].mean((-2, -1)),
                        u1[:, :, hh:, ww:].mean((-2, -1)),
                    ])
                    if r0 >= 0.22:
                        u1_coarse.append((r0, u1))
            # 2nd-order modulus cascade (j2 > j1 scale ordering, 4 orientations)
            for r1, u1 in u1_coarse[:4]:  # 4 orientations from r0=0.22
                uf = torch.fft.fft2(u1, dim=(-2, -1), norm="ortho")
                r2, s2 = 0.10, 0.06
                for ang2 in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
                    psi2 = torch.exp(-0.5 * (((gy - r2 * math.sin(ang2)) ** 2 + (gx - r2 * math.cos(ang2)) ** 2) / (s2 ** 2)))
                    u2 = torch.fft.ifft2(uf * psi2.unsqueeze(0).unsqueeze(0), dim=(-2, -1), norm="ortho").abs()
                    feats.append(u2.mean((-2, -1)))
            outs.append(layernorm_apply(torch.cat(feats, dim=-1)).cpu())
        return torch.cat(outs, dim=0)

    Ftr, Fte = _scat(Xtr_s), _scat(Xte_s)
    lte, _ = fit_predict_kernel_ridge(Ftr, Y_tr, Fte, kernel="rbf", seed=seed)
    _sync()
    return compute_metrics(lte.numpy(), Y_te.cpu()), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# ResNet-18 (for full-50k CIFAR10 scaling check)
# ---------------------------------------------------------------------------
class _BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.short = nn.Sequential() if (stride == 1 and in_c == out_c) else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c)
        )

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.short(x))


class ResNet18Small(nn.Module):
    def __init__(self, in_c, n_classes):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_c, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.l1 = nn.Sequential(_BasicBlock(64, 64, 1), _BasicBlock(64, 64, 1))
        self.l2 = nn.Sequential(_BasicBlock(64, 128, 2), _BasicBlock(128, 128, 1))
        self.l3 = nn.Sequential(_BasicBlock(128, 256, 2), _BasicBlock(256, 256, 1))
        self.l4 = nn.Sequential(_BasicBlock(256, 512, 2), _BasicBlock(512, 512, 1))
        self.head = nn.Linear(512, n_classes)

    def forward(self, x):
        h = self.l4(self.l3(self.l2(self.l1(self.stem(x)))))
        return self.head(h.mean(dim=(2, 3)))


def train_resnet18(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, max_epochs=30, patience=7, seed=0):
    set_seed(seed)
    model = ResNet18Small(X_tr.shape[3], Y_tr.shape[1]).to(DEV)
    use_amp = (DEV.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    y_tr_cls = torch.argmax(Y_tr, dim=1).to(DEV)
    counts = torch.bincount(y_tr_cls, minlength=Y_tr.shape[1]).float().clamp(min=1.0)
    cw = (counts.sum() / (Y_tr.shape[1] * counts)).clamp(max=5.0)
    lossf = nn.CrossEntropyLoss(weight=cw)
    Xtr_d = X_tr.permute(0, 3, 1, 2).to(DEV).float()
    Xva_d = X_va.permute(0, 3, 1, 2).to(DEV).float()
    Xte_d = X_te.permute(0, 3, 1, 2).to(DEV).float()
    N, bs = Xtr_d.shape[0], 128
    best_va, best_st, bad = -1.0, None, 0
    _sync(); t0 = time.perf_counter()
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(N, device=DEV)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = Xtr_d[idx], y_tr_cls[idx]
            if xb.shape[0] < 2:
                continue
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = lossf(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_l = torch.cat([model(Xva_d[vs:vs + 256]).float().cpu() for vs in range(0, Xva_d.shape[0], 256)], 0)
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
        te_l = torch.cat([model(Xte_d[vs:vs + 256]).float().cpu() for vs in range(0, Xte_d.shape[0], 256)], 0)
    _sync()
    return compute_metrics(te_l.numpy(), Y_te.cpu()), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# PART 1: Multi-Seed Stage D + 2nd-Order cGCV-2 + Exact Woodbury LOSO
# ---------------------------------------------------------------------------
def run_part1_stage_d():
    ckpt = os.path.join(CKPT_DIR, "part1_stage_d_multiseed.json")
    if os.path.exists(ckpt):
        print("[SKIP] Part 1 already checkpointed.", flush=True)
        return
    print("\n" + "=" * 78 + "\nPART 1: STAGE D MULTI-SEED (5 seeds) + cGCV-2 + WOODBURY LOSO\n" + "=" * 78, flush=True)
    seeds = [0] if DRY_RUN else [0, 1, 2, 3, 4]
    all_rows, summary = [], {}
    for ds_key in ("ecg5000", "ptbxl"):
        label, _, X_tv, Y_tv, _, _ = _load_prepared(ds_key)
        N_sub = min(X_tv.shape[0], 100)
        seed_metrics = {k: {"rho": [], "mae": [], "argmin": []} for k in ("iid", "cgcv1", "cgcv2", "woodbury")}
        true_argmins = []
        for s in seeds:
            idx = torch.tensor(_stratified_probe_idx(Y_tv, N_sub, seed=s), dtype=torch.long)
            Xs, Ys = X_tv[idx].to(DEV).float(), Y_tv[idx].to(DEV).float()
            Xa = concat_ones(Xs.unfold(1, 3, 1).flatten(start_dim=2))
            set_seed(s)
            Q = make_Q(Xa.shape[-1] - 1, 32, orthogonal=True, device=DEV)
            U = make_U(Ys.shape[1], 32, gain=0.8, orthogonal=True, device=DEV)
            Zt = synthesize_targets(Xa[..., :-1], Ys.unsqueeze(1), Q, U, g="tanh", label_gain=None)
            N_s, P_s, m_s = Xa.shape
            n_tok = N_s * P_s
            G_norm = (Xa.reshape(-1, m_s).T @ Xa.reshape(-1, m_s)) / n_tok
            B_norm = (Xa.reshape(-1, m_s).T @ Zt.reshape(-1, 32)) / n_tok
            z_ss = float((Zt * Zt).sum().item()) / n_tok

            curves = {}
            for md in ("iid", "cgcv1", "cgcv2", "woodbury"):
                _, _, sc = cgcv_solve(G_norm, B_norm, z_ss, N_s, P_s, [(Xa, Zt)], mode=md, return_diag=True)
                curves[md] = [v / 32.0 for v in sc]

            # Brute-force exact LOSO MSE
            G_tot, B_tot = G_norm.double() * n_tok, B_norm.double() * n_tok
            true_loso = []
            for lc in CGCV_LAM_GRID:
                ls = 0.0
                for i in range(N_s):
                    Xi, Zi = Xa[i].double(), Zt[i].double()
                    Wi = torch.linalg.solve(G_tot - Xi.T @ Xi + lc * (n_tok - P_s) * torch.eye(m_s, device=DEV, dtype=torch.float64), B_tot - Xi.T @ Zi)
                    ls += float(((Zi - Xi @ Wi) ** 2).mean().item())
                true_loso.append(ls / N_s)

            true_argmins.append(CGCV_LAM_GRID[int(np.argmin(true_loso))])
            for md in ("iid", "cgcv1", "cgcv2", "woodbury"):
                rho = float(stats.spearmanr(true_loso, curves[md]).statistic)
                mae = float(np.mean(np.abs(np.array(true_loso) - np.array(curves[md]))))
                seed_metrics[md]["rho"].append(rho)
                seed_metrics[md]["mae"].append(mae)
                seed_metrics[md]["argmin"].append(CGCV_LAM_GRID[int(np.argmin(curves[md]))])
            for li, lc in enumerate(CGCV_LAM_GRID):
                all_rows.append({
                    "dataset": label, "seed": s, "lambda": lc,
                    "true_loso": true_loso[li], "iid": curves["iid"][li],
                    "cgcv1": curves["cgcv1"][li], "cgcv2": curves["cgcv2"][li],
                    "woodbury": curves["woodbury"][li],
                })
        summary[label] = {
            "true_argmin_by_seed": true_argmins,
            "methods": {
                md: {
                    "rho_mean": round(float(np.mean(v["rho"])), 4),
                    "rho_sd": round(float(np.std(v["rho"], ddof=1)) if len(v["rho"]) > 1 else 0.0, 4),
                    "mae_mean": round(float(np.mean(v["mae"])), 7),
                    "mae_sd": round(float(np.std(v["mae"], ddof=1)) if len(v["mae"]) > 1 else 0.0, 7),
                    "argmin_by_seed": v["argmin"],
                    "argmin_match_rate": round(float(np.mean([a == b for a, b in zip(v["argmin"], true_argmins)])), 3),
                } for md, v in seed_metrics.items()
            },
        }
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, "val_stage_d_curves.csv"), index=False)
    _save_json(summary, ckpt)
    _save_json(summary, os.path.join(OUT_DIR, "val_stage_d_multiseed.json"))
    print("PART 1 DONE:", json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# PART 2: Strictly Inductive scales_tr + Per-Branch VRAM + 2x2 Factorial
# ---------------------------------------------------------------------------
def run_sefp_inductive_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=42, E=3):
    _sync(); t0 = time.perf_counter()
    _reset_vram()
    afc_eb = afc_select(ds_key, X_tr, Y_tr, cgcv_mode="cgcv1", afc_type="ebafc", seed=seed)

    # Branch 1 (cGCV + EB-AFC) with isolated VRAM
    _reset_vram(); _sync(); tb1 = time.perf_counter()
    b1_tr, b1_te = extract_sefp_branch(ds_key, X_tr, Y_tr, X_te, cond_mode=afc_eb, cgcv_mode="cgcv1", E=E, seed=seed)
    l1_te, l1_tr = [], []
    for e_i in range(E):
        Ftr_c, fn_c = _fit_head_cond(b1_tr[e_i].to(DEV), afc_eb)
        lt, _, ltr = fit_predict_kernel_ridge(Ftr_c, Y_tr, fn_c(b1_te[e_i].to(DEV)), kernel="linear", seed=seed + e_i, return_tr_logits=True)
        l1_te.append(lt); l1_tr.append(ltr)
    z1_te, z1_tr = sum(l1_te) / E, sum(l1_tr) / E
    _sync(); dt_b1 = time.perf_counter() - tb1; vm_b1 = _peak_vram_mb()

    # Branch 2 (K_SB) with isolated VRAM
    _reset_vram(); _sync(); tb2 = time.perf_counter()
    sb_tr, sb_te, sb_scales = extract_sb_features(ds_key, X_tr, Y_tr, X_te)
    z2_te, _, z2_tr = fit_predict_kernel_ridge(sb_tr, Y_tr, sb_te, kernel="rbf", seed=seed, return_tr_logits=True)
    _sync(); dt_b2 = time.perf_counter() - tb2; vm_b2 = _peak_vram_mb()

    # Branch 3 (K_ZCA) with isolated VRAM
    _reset_vram(); _sync(); tb3 = time.perf_counter()
    zca_tr, zca_te = extract_zca_patchbank(ds_key, X_tr, X_te, seed=seed)
    z3_te, _, z3_tr = fit_predict_kernel_ridge(zca_tr, Y_tr, zca_te, kernel="rbf", seed=seed, return_tr_logits=True)
    _sync(); dt_b3 = time.perf_counter() - tb3; vm_b3 = _peak_vram_mb()

    # Naive in-sample weights + train-only scales
    w_naive, scales_in = fit_simplex_weights([z1_tr, z2_tr, z3_tr], Y_tr)

    # Inner-CV OOF stacking with isolated VRAM
    _reset_vram(); _sync(); toof = time.perf_counter()
    y_cls = np.argmax(_to_np(Y_tr), axis=1)
    k_stk = min(3, int(np.bincount(y_cls).min())) if len(y_cls) > 0 else 0
    if k_stk >= 2 and X_tr.shape[0] >= 12:
        skf = StratifiedKFold(n_splits=k_stk, shuffle=True, random_state=seed)
        oof1, oof2, oof3 = torch.zeros_like(Y_tr), torch.zeros_like(Y_tr), torch.zeros_like(Y_tr)
        for fi, (it, iv) in enumerate(skf.split(np.zeros(len(y_cls)), y_cls)):
            it_t, iv_t = torch.tensor(it, dtype=torch.long), torch.tensor(iv, dtype=torch.long)
            f1t, f1v = extract_sefp_branch(ds_key, X_tr[it_t], Y_tr[it_t], X_tr[iv_t], cond_mode=afc_eb, cgcv_mode="cgcv1", E=1, seed=seed * 10 + fi)
            F1t, fn1 = _fit_head_cond(f1t[0].to(DEV), afc_eb)
            oof1[iv_t], _ = fit_predict_kernel_ridge(F1t, Y_tr[it_t], fn1(f1v[0].to(DEV)), kernel="linear", seed=seed + fi)
            oof2[iv_t], _ = fit_predict_kernel_ridge(sb_tr[it_t], Y_tr[it_t], sb_tr[iv_t], kernel="rbf", seed=seed + fi)
            oof3[iv_t], _ = fit_predict_kernel_ridge(zca_tr[it_t], Y_tr[it_t], zca_tr[iv_t], kernel="rbf", seed=seed + fi)
        w_unb, scales_tr = fit_simplex_weights([oof1, oof2, oof3], Y_tr)
        w_12, _ = fit_simplex_weights([oof1, oof2], Y_tr)
        w_13, _ = fit_simplex_weights([oof1, oof3], Y_tr)
        w_23, _ = fit_simplex_weights([oof2, oof3], Y_tr)
    else:
        w_unb = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        w_12 = w_13 = w_23 = np.array([0.5, 0.5])
        scales_tr = scales_in
    _sync(); dt_oof = time.perf_counter() - toof; vm_oof = _peak_vram_mb()
    dt_full = time.perf_counter() - t0
    vm_total = max(vm_b1, vm_b2, vm_b3, vm_oof)

    # STRICTLY INDUCTIVE scales_tr (primary!) vs legacy scales_te (diagnostic only!)
    scales_te = [max(float(np.std(_to_np(z))), 1e-4) for z in (z1_te, z2_te, z3_te)]
    z_full_ind = combine_branch_logits([z1_te, z2_te, z3_te], w_unb, scales_tr)
    z_full_leg = combine_branch_logits([z1_te, z2_te, z3_te], w_unb, scales_te)
    z_naive_ind = combine_branch_logits([z1_te, z2_te, z3_te], w_naive, scales_in)
    z_13_ind = combine_branch_logits([z1_te, z3_te], w_13, [scales_tr[0], scales_tr[2]])
    z_23_ind = combine_branch_logits([z2_te, z3_te], w_23, [scales_tr[1], scales_tr[2]])
    z_12_ind = combine_branch_logits([z1_te, z2_te], w_12, [scales_tr[0], scales_tr[1]])

    y_np = _to_np(Y_te)
    res = {
        "SE-FP Full (Inductive scales_tr)": (compute_metrics(z_full_ind, y_np), dt_full, vm_total),
        "SE-FP Full (Legacy scales_te)":    (compute_metrics(z_full_leg, y_np), dt_full, vm_total),
        "SE-FP Naive (Inductive)":          (compute_metrics(z_naive_ind, y_np), dt_b1 + dt_b2 + dt_b3, max(vm_b1, vm_b2, vm_b3)),
        "SE-FP B1 (cGCV+EB-AFC)":           (compute_metrics(_to_np(z1_te), y_np), dt_b1, vm_b1),
        "SE-FP B2 (K_SB)":                  (compute_metrics(_to_np(z2_te), y_np), dt_b2, vm_b2),
        "SE-FP B3 (K_ZCA)":                 (compute_metrics(_to_np(z3_te), y_np), dt_b3, vm_b3),
        "SE-FP B1+B2 (Inductive)":          (compute_metrics(z_12_ind, y_np), dt_b1 + dt_b2 + 0.5 * dt_oof, max(vm_b1, vm_b2, vm_oof)),
        "SE-FP B1+B3 (Inductive)":          (compute_metrics(z_13_ind, y_np), dt_b1 + dt_b3 + 0.5 * dt_oof, max(vm_b1, vm_b3, vm_oof)),
        "SE-FP B2+B3 (Inductive)":          (compute_metrics(z_23_ind, y_np), dt_b2 + dt_b3 + 0.5 * dt_oof, max(vm_b2, vm_b3, vm_oof)),
    }
    meta = {
        "afc_eb": afc_eb,
        "sb_scales": list(sb_scales),
        "w_naive": [round(float(x), 4) for x in w_naive],
        "w_unbiased": [round(float(x), 4) for x in w_unb],
        "scales_tr": [round(float(x), 5) for x in scales_tr],
        "scales_te": [round(float(x), 5) for x in scales_te],
        "vram_b1_mb": round(vm_b1, 1), "vram_b2_mb": round(vm_b2, 1),
        "vram_b3_mb": round(vm_b3, 1), "vram_oof_mb": round(vm_oof, 1),
        "dt_b1_s": round(dt_b1, 2), "dt_b2_s": round(dt_b2, 2),
        "dt_b3_s": round(dt_b3, 2), "dt_oof_s": round(dt_oof, 2),
    }
    return res, meta, (zca_tr, zca_te)


def run_part2_inductive_and_factorial():
    print("\n" + "=" * 78 + "\nPART 2: INDUCTIVE scales_tr + PER-BRANCH VRAM + 2x2 FACTORIAL (12 DS)\n" + "=" * 78, flush=True)
    fold_cap = 1 if DRY_RUN else N_FOLDS
    all_rows, fac_rows, vram_rows = [], [], []
    for ds_key in ALL_DATASETS:
        ck_ind = os.path.join(CKPT_DIR, f"p2_ind_{ds_key}.csv")
        ck_fac = os.path.join(CKPT_DIR, f"p2_fac_{ds_key}.csv")
        ck_vr = os.path.join(CKPT_DIR, f"p2_vram_{ds_key}.csv")
        label, fam, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        if os.path.exists(ck_ind) and os.path.exists(ck_fac) and os.path.exists(ck_vr):
            print(f"[SKIP] Part 2 {label} checkpointed.", flush=True)
            all_rows.extend(pd.read_csv(ck_ind).to_dict("records"))
            fac_rows.extend(pd.read_csv(ck_fac).to_dict("records"))
            vram_rows.extend(pd.read_csv(ck_vr).to_dict("records"))
            continue
        print(f"\n=== [P2] {label} ({fam}) | folds={fold_cap} ===", flush=True)
        folds = _make_folds(Y_tv, n_folds=N_FOLDS, seed=42)
        ds_ind, ds_fac, ds_vr = [], [], []
        for fold in range(fold_cap):
            X_tr, Y_tr, _, _ = _split_fold(ds_key, fold, X_tv, Y_tv, folds)
            res, meta, _ = run_sefp_inductive_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=fold, E=3)
            for mname, (met, dt, vm) in res.items():
                ds_ind.append({
                    "dataset": label, "ds_key": ds_key, "fold": fold, "method": mname,
                    "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "f1": met["f1"] * 100.0,
                    "time_s": dt, "vram_mb": vm,
                })
            ds_vr.append({"dataset": label, "ds_key": ds_key, "fold": fold, **meta})

            # Exact 2x2 factorial (skip re-running cGCV+EB-AFC, reuse res['SE-FP B1 (cGCV+EB-AFC)']!)
            met_ce = res["SE-FP B1 (cGCV+EB-AFC)"][0]
            ds_fac.append({"dataset": label, "ds_key": ds_key, "fold": fold, "cgcv": 1, "ebafc": 1, "cond": meta["afc_eb"],
                           "auc": met_ce["auc"] * 100.0, "acc": met_ce["acc"] * 100.0, "f1": met_ce["f1"] * 100.0})
            afc_ho_iid = afc_select(ds_key, X_tr, Y_tr, cgcv_mode="iid", afc_type="holdout", seed=fold)
            afc_eb_iid = afc_select(ds_key, X_tr, Y_tr, cgcv_mode="iid", afc_type="ebafc", seed=fold)
            afc_ho_cgcv = afc_select(ds_key, X_tr, Y_tr, cgcv_mode="cgcv1", afc_type="holdout", seed=fold)
            for cgcv_flag, cmode, afc_flag, cm in [
                (0, "iid",   0, afc_ho_iid),
                (0, "iid",   1, afc_eb_iid),
                (1, "cgcv1", 0, afc_ho_cgcv),
            ]:
                bt, be = extract_sefp_branch(ds_key, X_tr, Y_tr, X_te, cond_mode=cm, cgcv_mode=cmode, E=3, seed=fold)
                ls = []
                for e_i in range(3):
                    Ft, fnc = _fit_head_cond(bt[e_i].to(DEV), cm)
                    lt, _ = fit_predict_kernel_ridge(Ft, Y_tr, fnc(be[e_i].to(DEV)), kernel="linear", seed=fold + e_i)
                    ls.append(lt)
                met_f = compute_metrics(_to_np(sum(ls) / 3.0), _to_np(Y_te))
                ds_fac.append({"dataset": label, "ds_key": ds_key, "fold": fold, "cgcv": cgcv_flag, "ebafc": afc_flag, "cond": cm,
                               "auc": met_f["auc"] * 100.0, "acc": met_f["acc"] * 100.0, "f1": met_f["f1"] * 100.0})
            if fold == 0 or fold == fold_cap - 1:
                a_tr = res["SE-FP Full (Inductive scales_tr)"][0]["auc"] * 100.0
                a_te = res["SE-FP Full (Legacy scales_te)"][0]["auc"] * 100.0
                print(f"  [f{fold}] ind={a_tr:.2f} leg={a_te:.2f} diff={a_tr-a_te:+.3f} | vram(B1/B2/B3/OOF)={meta['vram_b1_mb']:.0f}/{meta['vram_b2_mb']:.0f}/{meta['vram_b3_mb']:.0f}/{meta['vram_oof_mb']:.0f} MB", flush=True)
        pd.DataFrame(ds_ind).to_csv(ck_ind, index=False)
        pd.DataFrame(ds_fac).to_csv(ck_fac, index=False)
        pd.DataFrame(ds_vr).to_csv(ck_vr, index=False)
        all_rows.extend(ds_ind); fac_rows.extend(ds_fac); vram_rows.extend(ds_vr)

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, "val_inductive_folds.csv"), index=False)
    pd.DataFrame(fac_rows).to_csv(os.path.join(OUT_DIR, "val_factorial_2x2_folds.csv"), index=False)
    pd.DataFrame(vram_rows).to_csv(os.path.join(OUT_DIR, "val_per_branch_vram.csv"), index=False)
    # Compact summaries
    ind_df = pd.DataFrame(all_rows)
    ind_df.groupby(["dataset", "method"], as_index=False)[["auc", "acc", "f1", "time_s", "vram_mb"]].agg(["mean", "std"]).to_csv(
        os.path.join(OUT_DIR, "val_inductive_summary.csv")
    )
    fac_df = pd.DataFrame(fac_rows)
    fac_df.groupby(["dataset", "cgcv", "ebafc"], as_index=False)[["auc", "acc", "f1"]].mean().to_csv(
        os.path.join(OUT_DIR, "val_factorial_2x2_summary.csv"), index=False
    )
    print("PART 2 DONE.", flush=True)


# ---------------------------------------------------------------------------
# PART 3: Matched-Front-End Peers (ZCA) + 2nd-Order 2D Scattering
# ---------------------------------------------------------------------------
def run_part3_fair_peers():
    print("\n" + "=" * 78 + "\nPART 3: MATCHED-FRONT-END PEERS (ZCA) + 2ND-ORDER 2D SCATTERING\n" + "=" * 78, flush=True)
    fold_cap = 1 if DRY_RUN else N_FOLDS
    all_rows = []
    for ds_key in ALL_DATASETS:
        ck = os.path.join(CKPT_DIR, f"p3_peers_{ds_key}.csv")
        label, fam, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        if os.path.exists(ck):
            print(f"[SKIP] Part 3 {label} checkpointed.", flush=True)
            all_rows.extend(pd.read_csv(ck).to_dict("records"))
            continue
        print(f"\n=== [P3] {label} | folds={fold_cap} ===", flush=True)
        folds = _make_folds(Y_tv, n_folds=N_FOLDS, seed=42)
        ds_rows = []
        for fold in range(fold_cap):
            X_tr, Y_tr, _, _ = _split_fold(ds_key, fold, X_tv, Y_tv, folds)
            zca_tr, zca_te = extract_zca_patchbank(ds_key, X_tr, X_te, seed=fold)
            for mname, fn_c in [
                ("K-ELM (ZCA)", lambda: run_kelm_feat(zca_tr, Y_tr, zca_te, Y_te, seed=fold)),
                ("BLS (ZCA)", lambda: run_bls_feat(zca_tr, Y_tr, zca_te, Y_te, seed=fold)),
                ("edRVFL (ZCA)", lambda: run_edrvfl_feat(zca_tr, Y_tr, zca_te, Y_te, seed=fold)),
            ]:
                met, dt = fn_c()
                ds_rows.append({"dataset": label, "ds_key": ds_key, "fold": fold, "method": mname,
                                "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "f1": met["f1"] * 100.0, "time_s": dt})
            if ds_key in STD_2D:
                met_s, dt_s = run_scattering2d_2nd_order(ds_key, X_tr, Y_tr, X_te, Y_te, seed=fold)
                ds_rows.append({"dataset": label, "ds_key": ds_key, "fold": fold, "method": "Scattering-2nd (2D)",
                                "auc": met_s["auc"] * 100.0, "acc": met_s["acc"] * 100.0, "f1": met_s["f1"] * 100.0, "time_s": dt_s})
        pd.DataFrame(ds_rows).to_csv(ck, index=False)
        all_rows.extend(ds_rows)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "val_fair_peers_folds.csv"), index=False)
    df.groupby(["dataset", "method"], as_index=False)[["auc", "acc", "f1", "time_s"]].mean().to_csv(
        os.path.join(OUT_DIR, "val_fair_peers_summary.csv"), index=False
    )
    print("PART 3 DONE.", flush=True)


# ---------------------------------------------------------------------------
# PART 4: Uniformly Validation-Tuned BP (Matched) across 9 Remaining Datasets
# ---------------------------------------------------------------------------
def _bp_tuned_generic(ds_key, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=0):
    grid = ((3e-4, False), (1e-3, False), (1e-3, True))
    ep_cap = 2 if DRY_RUN else (30 if X_tr.shape[0] > 1000 else 50)
    pat = 6 if X_tr.shape[0] > 1000 else 10
    bs = 128 if X_tr.shape[0] > 1000 else min(32, max(16, X_tr.shape[0] // 8))
    best_sc, best_met, best_cfg = -1.0, None, None
    _sync(); t0 = time.perf_counter()
    for lr, weighted in grid:
        set_seed(seed)
        if ds_key == "fmnist":
            mod = MLPBP(X_tr.shape[1], Y_tr.shape[1], (1000, 1000, 1000))
            xt, xv, xe = X_tr, X_va, X_te
        elif ds_key in ("ecg5000", "ptbxl", "promoters"):
            mod = Conv1dBP(X_tr.shape[2], X_tr.shape[1], Y_tr.shape[1], 32, 4)
            xt, xv, xe = X_tr.permute(0, 2, 1), X_va.permute(0, 2, 1), X_te.permute(0, 2, 1)
        elif ds_key == "cifar2":
            _, H, W, C = X_tr.shape
            mod = ViTBP(H, W, C, Y_tr.shape[1], 4, 64, 8, 4, 64)
            xt, xv, xe = X_tr, X_va, X_te
        else:
            hd = 64 if ds_key == "cifar10" else 16
            mod = Conv2dBP(X_tr.shape[3], Y_tr.shape[1], hd, 4)
            xt, xv, xe = X_tr.permute(0, 3, 1, 2), X_va.permute(0, 3, 1, 2), X_te.permute(0, 3, 1, 2)
        _, te_m, _, _, l_va, _ = _train_bp(
            mod, xt, Y_tr, xv, Y_va, xe, Y_te,
            lr=lr, patience=pat, max_epochs=ep_cap, batch_size=bs,
            weight_decay=1e-4, weighted=weighted, return_logits=True,
        )
        mv = compute_metrics(l_va.numpy(), Y_va.cpu())
        sc = mv["auc"] + mv["acc"]
        if sc > best_sc:
            best_sc, best_met, best_cfg = sc, te_m, f"lr={lr},w={weighted}"
    _sync()
    return best_met, time.perf_counter() - t0, best_cfg


def run_part4_bp_tuned():
    print("\n" + "=" * 78 + "\nPART 4: UNIFORMLY TUNED BP (MATCHED) ACROSS 9 REMAINING DATASETS\n" + "=" * 78, flush=True)
    fold_cap = 1 if DRY_RUN else N_FOLDS
    all_rows = []
    for ds_key in UNTUNED_BP_DS:
        ck = os.path.join(CKPT_DIR, f"p4_bptuned_{ds_key}.csv")
        label, _, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        if os.path.exists(ck):
            print(f"[SKIP] Part 4 {label} checkpointed.", flush=True)
            all_rows.extend(pd.read_csv(ck).to_dict("records"))
            continue
        print(f"\n=== [P4] BP (Tuned) {label} | folds={fold_cap} ===", flush=True)
        folds = _make_folds(Y_tv, n_folds=N_FOLDS, seed=42)
        ds_rows = []
        for fold in range(fold_cap):
            X_tr, Y_tr, X_va, Y_va = _split_fold(ds_key, fold, X_tv, Y_tv, folds)
            met, dt, cfg = _bp_tuned_generic(ds_key, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
            ds_rows.append({"dataset": label, "ds_key": ds_key, "fold": fold, "method": "BP (Matched, Tuned)",
                            "cfg": cfg, "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "f1": met["f1"] * 100.0, "time_s": dt})
        pd.DataFrame(ds_rows).to_csv(ck, index=False)
        all_rows.extend(ds_rows)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "val_bp_tuned_folds.csv"), index=False)
    df.groupby(["dataset", "method"], as_index=False)[["auc", "acc", "f1", "time_s"]].agg(["mean", "std"]).to_csv(
        os.path.join(OUT_DIR, "val_bp_tuned_summary.csv")
    )
    print("PART 4 DONE.", flush=True)


# ---------------------------------------------------------------------------
# PART 5: Full-50k CIFAR10 Scaling Check (5-fold CV, 40k train / 10k val)
# ---------------------------------------------------------------------------
def run_part5_cifar10_full50k():
    ck = os.path.join(CKPT_DIR, "p5_cifar10_50k.csv")
    if os.path.exists(ck):
        print("[SKIP] Part 5 CIFAR10-50k checkpointed.", flush=True)
        return
    print("\n" + "=" * 78 + "\nPART 5: FULL-50K CIFAR10 (3-FOLD CV, 40K/10K)\n" + "=" * 78, flush=True)
    _, _, X_tv, Y_tv, X_te, Y_te = _load_prepared("cifar10")
    folds = _make_folds(Y_tv, n_folds=5, seed=42)
    fcap = 1 if DRY_RUN else 3
    rows = []
    for fold in range(fcap):
        va_m = folds == fold
        X_tr, Y_tr = X_tv[~va_m], Y_tv[~va_m]
        X_va, Y_va = X_tv[va_m], Y_tv[va_m]
        print(f"  [CIFAR10-50k f{fold}] N_tr={X_tr.shape[0]} N_va={X_va.shape[0]}", flush=True)
        res, meta, (zca_tr, zca_te) = run_sefp_inductive_fold("cifar10", X_tr, Y_tr, X_te, Y_te, seed=fold, E=3)
        for mname, (met, dt, vm) in res.items():
            rows.append({"dataset": "CIFAR10-50k", "fold": fold, "method": mname,
                         "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": vm})
        # Peers & Deep
        for mname, fn_c in [
            ("K-ELM (Raw)", lambda: run_kelm_feat(layernorm_apply(X_tr.reshape(X_tr.shape[0], -1)), Y_tr, layernorm_apply(X_te.reshape(X_te.shape[0], -1)), Y_te, seed=fold)),
            ("BLS (Raw)", lambda: run_bls_feat(layernorm_apply(X_tr.reshape(X_tr.shape[0], -1)), Y_tr, layernorm_apply(X_te.reshape(X_te.shape[0], -1)), Y_te, seed=fold)),
            ("K-ELM (ZCA)", lambda: run_kelm_feat(zca_tr, Y_tr, zca_te, Y_te, seed=fold)),
            ("Scattering-2nd (2D)", lambda: run_scattering2d_2nd_order("cifar10", X_tr, Y_tr, X_te, Y_te, seed=fold)),
        ]:
            met, dt = fn_c()
            rows.append({"dataset": "CIFAR10-50k", "fold": fold, "method": mname,
                         "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "f1": met["f1"] * 100.0, "time_s": dt, "vram_mb": 0.0})
        met_bp, dt_bp, _ = _bp_tuned_generic("cifar10", X_tr, Y_tr, X_va, Y_va, X_te, Y_te, seed=fold)
        rows.append({"dataset": "CIFAR10-50k", "fold": fold, "method": "BP (Matched, Tuned)",
                     "auc": met_bp["auc"] * 100.0, "acc": met_bp["acc"] * 100.0, "f1": met_bp["f1"] * 100.0, "time_s": dt_bp, "vram_mb": 0.0})
        met_rn, dt_rn = train_resnet18(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, max_epochs=2 if DRY_RUN else 30, patience=7, seed=fold)
        rows.append({"dataset": "CIFAR10-50k", "fold": fold, "method": "ResNet-18",
                     "auc": met_rn["auc"] * 100.0, "acc": met_rn["acc"] * 100.0, "f1": met_rn["f1"] * 100.0, "time_s": dt_rn, "vram_mb": 0.0})
        print(f"    SE-FP(ind)={res['SE-FP Full (Inductive scales_tr)'][0]['auc']*100:.2f}/{res['SE-FP Full (Inductive scales_tr)'][0]['acc']*100:.2f} | ResNet18={met_rn['auc']*100:.2f}/{met_rn['acc']*100:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ck, index=False)
    df.to_csv(os.path.join(OUT_DIR, "val_cifar10_50k_folds.csv"), index=False)
    df.groupby("method", as_index=False)[["auc", "acc", "f1", "time_s", "vram_mb"]].mean().to_csv(
        os.path.join(OUT_DIR, "val_cifar10_50k_summary.csv"), index=False
    )
    print("PART 5 DONE.", flush=True)


# ---------------------------------------------------------------------------
# PART 6: Strictly Inductive scales_tr Few-Shot Check (4 cohorts, 5 draws)
# ---------------------------------------------------------------------------
def run_part6_fewshot_inductive():
    ck = os.path.join(CKPT_DIR, "p6_fewshot_ind.csv")
    if os.path.exists(ck):
        print("[SKIP] Part 6 Few-shot inductive checkpointed.", flush=True)
        return
    print("\n" + "=" * 78 + "\nPART 6: STRICTLY INDUCTIVE FEW-SHOT CHECK (scales_tr vs scales_te)\n" + "=" * 78, flush=True)
    specs = {"pneumonia": [5, 10, 20, 40], "cxr": [5, 10, 20, 50], "oct": [5, 10, 20, 50], "breast": [5, 10, 20, 40]}
    reps = 1 if DRY_RUN else FS_REPS
    rows = []
    for ds_key, n_list in specs.items():
        label, _, X_tv, Y_tv, X_te, Y_te = _load_prepared(ds_key)
        for nc in n_list:
            for rep in range(reps):
                X_big, Y_big = subsample_dataset(X_tv, Y_tv, n_per_class=nc + max(4, min(nc, 10)), seed=5000 + rep * 17 + nc)
                yc = torch.argmax(Y_big, dim=1)
                tr_i = torch.cat([torch.where(yc == c)[0][:nc] for c in range(Y_big.shape[1])])
                X_tr, Y_tr = X_big[tr_i], Y_big[tr_i]
                res, _, _ = run_sefp_inductive_fold(ds_key, X_tr, Y_tr, X_te, Y_te, seed=rep, E=3)
                for mname in ("SE-FP Full (Inductive scales_tr)", "SE-FP Full (Legacy scales_te)", "SE-FP B1 (cGCV+EB-AFC)", "SE-FP B2 (K_SB)", "SE-FP B3 (K_ZCA)"):
                    met, dt, vm = res[mname]
                    rows.append({"dataset": label, "n_c": nc, "rep": rep, "method": mname,
                                 "auc": met["auc"] * 100.0, "acc": met["acc"] * 100.0, "time_s": dt, "vram_mb": vm})
            print(f"  [P6-FS] {label} Nc={nc} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ck, index=False)
    df.to_csv(os.path.join(OUT_DIR, "val_fewshot_inductive.csv"), index=False)
    print("PART 6 DONE.", flush=True)


def main():
    t0 = time.perf_counter()
    manifest = {
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "device": str(DEV), "dtype": "float32", "n_folds": N_FOLDS, "fs_reps": FS_REPS,
        "dry_run": DRY_RUN, "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    _save_json(manifest, os.path.join(OUT_DIR, "val_manifest.json"))
    print("PATCH MANIFEST:", json.dumps(manifest, indent=2), flush=True)

    run_part1_stage_d()
    run_part2_inductive_and_factorial()
    run_part3_fair_peers()
    run_part4_bp_tuned()
    run_part5_cifar10_full50k()
    run_part6_fewshot_inductive()

    elapsed = (time.perf_counter() - t0) / 60.0
    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    manifest["total_minutes"] = round(elapsed, 2)
    _save_json(manifest, os.path.join(OUT_DIR, "val_manifest.json"))
    print(f"\nALL EXTENDED VALIDATION PARTS COMPLETE in {elapsed:.2f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
