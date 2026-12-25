"""
Spectral-Effective Forward Projection v2 — core library.
Team 8, Semester 6, Amrita Vishwa Vidyapeetham.

Implements the final modified architecture on top of Forward Projection:
  1. Adaptive Feature Conditioning (AFC): LN / Feature-Standardization (FS) / ZCA / raw+ones
  2. Variance-calibrated, QR-orthogonalized targets with label gain rho (g = tanh)
  3. Adaptive Solver Switch: Dual Kernel Ridge (N < m, linear LOOCV / RBF LOOCV)
     vs Primal Ridge with closed-form GCV auto-lambda (N >= m); Streaming RLS (Sherman-Morrison)
  4. Multi-scale pooled GCV head for convnets; ridge head for MLPs
  5. Projection Ensembling (E seeds, logits averaged)
  6. Exact Invertible Local Readout (artanh + U^+) and optional
     Residual Error-Guided Targets (RGT) for deeper layers.

All solvers are closed-form, feedback-free, single-pass (no backpropagation).
"""
import math, os, time, random
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

if os.environ.get("SEFP_NUM_THREADS"):
    torch.set_num_threads(int(os.environ["SEFP_NUM_THREADS"]))
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# Metrics / helpers (identical protocol to base paper and user's benchmarks)
# ---------------------------------------------------------------------------
def compute_metrics(logits, y_onehot):
    if torch.is_tensor(logits):
        logits = logits.detach().cpu()
    if torch.is_tensor(y_onehot):
        y_onehot = y_onehot.detach().cpu()
    logits_np = np.nan_to_num(np.asarray(logits, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    y_np = np.asarray(y_onehot, dtype=np.float64)
    y_true = np.argmax(y_np, axis=1)
    shifted = logits_np - np.max(logits_np, axis=1, keepdims=True)
    exp_l = np.exp(np.clip(shifted, -50.0, 50.0))
    denom = np.sum(exp_l, axis=1, keepdims=True)
    probs = np.where(denom > 0, exp_l / np.maximum(denom, 1e-12), 1.0 / y_np.shape[1])
    y_pred = np.argmax(probs, axis=1)
    n_classes = y_np.shape[1]
    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, probs[:, 1])
        else:
            auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.5
    return {"auc": float(auc),
            "acc": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def mean_sd_pct(vals):
    a = np.asarray(vals, dtype=float) * 100.0
    return f"{a.mean():.1f} ± {a.std():.1f}", float(a.mean()), float(a.std())


def mean_sd_sec(vals):
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.2f} ± {a.std():.2f}", float(a.mean()), float(a.std())


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def safe_solve(A, B):
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        A = torch.nan_to_num(A, nan=0.0, posinf=1e6, neginf=-1e6)
        B = torch.nan_to_num(B, nan=0.0, posinf=1e3, neginf=-1e3)
    try:
        return torch.linalg.solve(A, B)
    except RuntimeError:
        n = A.shape[0]
        jitter = max(float(torch.abs(torch.diag(A)).mean().item()) * 1e-3, 1e-2)
        try:
            return torch.linalg.solve(A + jitter * torch.eye(n, device=A.device, dtype=A.dtype), B)
        except RuntimeError:
            return torch.linalg.lstsq(A, B).solution


def concat_ones(x):
    return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)


def layernorm_apply(X, eps=1e-4):
    mu = X.mean(dim=-1, keepdim=True)
    var = X.var(dim=-1, unbiased=False, keepdim=True)
    return (X - mu) / torch.sqrt(var + eps)


def _l2_normalize_rows(X):
    return X / X.norm(dim=-1, keepdim=True).clamp(min=1e-6)


# ---------------------------------------------------------------------------
# 1. ADAPTIVE FEATURE CONDITIONING
# ---------------------------------------------------------------------------
class FeatureStandardizer:
    """Per-feature center+scale with shrinkage (FS mode).
    Token-level statistics are cached at fit time and frozen for inference.
    Preserves cross-feature amplitude ordering (vital for ECG / DNA), unlike row-wise LN."""

    def __init__(self, eps=1e-2, shrink=0.1):
        self.eps = eps
        self.shrink = shrink
        self.mu = None
        self.scale = None

    @torch.no_grad()
    def fit_stream(self, chunks, d):
        """chunks: iterable of (n_i, d) tensors (token matrices)."""
        s1 = None
        s2 = None
        n = 0
        for X in chunks:
            Xf = X.float()
            if s1 is None:
                s1 = torch.zeros(d, device=Xf.device, dtype=torch.float32)
                s2 = torch.zeros(d, device=Xf.device, dtype=torch.float32)
            s1 += Xf.sum(dim=0)
            s2 += (Xf * Xf).sum(dim=0)
            n += Xf.shape[0]
        if s1 is None:
            s1 = torch.zeros(d, dtype=torch.float32)
            s2 = torch.zeros(d, dtype=torch.float32)
        mu = s1 / max(n, 1)
        var = (s2 / max(n, 1) - mu * mu).clamp(min=0.0)
        mean_var = float(var.mean().item())
        var = (1.0 - self.shrink) * var + (self.shrink * mean_var + self.eps)
        self.mu = mu.unsqueeze(0)
        self.scale = torch.sqrt(var).unsqueeze(0)
        return self

    @torch.no_grad()
    def transform(self, X):
        return (X - self.mu) / self.scale


def fit_zca(X, eps=0.05, shrink=0.5, power=0.25):
    """Spectral-shrinkage fractional ZCA (identical to user's implementation)."""
    N, d = X.shape
    mu = X.mean(dim=0, keepdim=True)
    X_bar = X - mu
    raw_cov = (X_bar.T @ X_bar) / max(N, 1)
    mean_eig = max(float(torch.trace(raw_cov).item()) / max(d, 1), 1e-6)
    cov = (1.0 - shrink) * raw_cov + (shrink + eps) * mean_eig * torch.eye(d, device=X.device, dtype=X.dtype)
    evals, evecs = torch.linalg.eigh(cov)
    evals = torch.clamp(evals, min=0.5 * mean_eig)
    inv_p = (mean_eig ** power) * (evecs / (evals ** power).unsqueeze(0)) @ evecs.T
    return mu, inv_p


def apply_zca(X, mu, inv_p):
    return (X - mu) @ inv_p


def fit_zca_from_cov(raw_cov, mu, eps=0.05, shrink=0.5, power=0.25):
    """ZCA inverse-root from a precomputed raw covariance (memory-safe incremental path)."""
    d = raw_cov.shape[0]
    mean_eig = max(float(torch.trace(raw_cov).item()) / max(d, 1), 1e-6)
    cov = (1.0 - shrink) * raw_cov + (shrink + eps) * mean_eig * torch.eye(
        d, device=raw_cov.device, dtype=raw_cov.dtype
    )
    evals, evecs = torch.linalg.eigh(cov)
    evals = torch.clamp(evals, min=0.5 * mean_eig)
    inv_p = (mean_eig ** power) * (evecs / (evals ** power).unsqueeze(0)) @ evecs.T
    return mu, inv_p


class Conditioner:
    """mode in {'raw','ln','fs','zca'}; features() also appends the bias column."""
    def __init__(self, mode="ln", zca_eps=0.05, ln_eps=1e-4, fs_eps=1e-2):
        self.mode = mode
        self.zca_eps = zca_eps
        self.ln_eps = ln_eps
        self.fs = FeatureStandardizer(eps=fs_eps) if mode == "fs" else None
        self.mu = None
        self.inv_p = None

    @torch.no_grad()
    def fit_stream(self, chunks, d):
        if self.mode == "fs":
            self.fs.fit_stream(chunks, d)
        return self

    @torch.no_grad()
    def fit(self, X2d):
        if self.mode == "zca":
            self.mu, self.inv_p = fit_zca(X2d, eps=self.zca_eps)
        elif self.mode == "fs":
            self.fs.fit_stream([X2d], X2d.shape[1])
        return self

    @torch.no_grad()
    def __call__(self, X2d):
        if self.mode == "ln":
            return layernorm_apply(X2d, eps=self.ln_eps)
        if self.mode == "fs":
            return self.fs.transform(X2d)
        if self.mode == "zca":
            return apply_zca(X2d, self.mu, self.inv_p)
        return X2d  # raw

    @torch.no_grad()
    def features(self, X2d):
        return concat_ones(self(X2d))


# ---------------------------------------------------------------------------
# 2. TARGET SYNTHESIS (calibrated, orthogonal U, label gain)
# ---------------------------------------------------------------------------
def make_Q(m_in, m_out, orthogonal=False, generator=None, device=None):
    Q = torch.randn((m_in, m_out), generator=generator) / math.sqrt(max(m_in, 1))
    if orthogonal and m_out <= m_in:
        try:
            Qr, _ = torch.linalg.qr(Q)  # orthonormal columns: Q^T Q = I_{m_out}, unit column norm matching N(0, 1/m_in)
            Q = Qr
        except Exception:
            pass
    return Q.to(device) if device is not None else Q


def make_U(m_L, m_out, gain=1.0, orthogonal=True, generator=None, device=None):
    U = torch.randn((m_L, m_out), generator=generator) / math.sqrt(max(m_L, 1))
    if orthogonal and m_L >= 2:
        try:
            Ur, _ = torch.linalg.qr(U.T, mode="reduced")
            U = Ur.T  # rows orthonormal (m_L, m_out)
        except Exception:
            pass
    U = U * gain
    return U.to(device) if device is not None else U


def synthesize_targets(A_hat, Y, Q, U, g="tanh", label_gain=1.0, shift=0.0,
                       variance_match=True, return_gain=False):
    """Target potential. With variance_match=True the label term is rescaled so that
    std(tanh(Y U)) matches std(tanh(A_hat Q)) — an automatic, closed-form label gain
    (replaces the hand-tuned rho; rho=1/variance_match=False reproduces equal weighting)."""
    P = A_hat @ Q
    L = Y @ U
    if g == "tanh":
        ip, lp = torch.tanh(P), torch.tanh(L)
        if variance_match and label_gain is None:
            s_ip = float(ip.std().item())
            s_lp = float(lp.std().item())
            gain = (s_ip / max(s_lp, 1e-6)) if (s_ip > 0 and s_lp > 0) else 1.0
            gain = min(max(gain, 0.5), 8.0)
        else:
            gain = 1.0 if label_gain is None else label_gain
        Zt = ip + gain * lp + shift
        return (Zt, gain) if return_gain else Zt
    gain = 1.0 if label_gain is None else label_gain
    Zt = torch.sign(P) + gain * torch.sign(L) + shift
    return (Zt, gain) if return_gain else Zt


# ---------------------------------------------------------------------------
# 3. ADAPTIVE SOLVER SWITCH with GCV / LOOCV auto-tuning
# ---------------------------------------------------------------------------
LAM_GRID_PRIMAL = (1e-3, 0.1, 1.0, 5.0, 10.0, 50.0, 200.0)
LAM_GRID_DUAL = (0.01, 0.05, 0.5, 2.0, 10.0, 50.0, 200.0)


def primal_ridge_gcv(A_hat, Z_tilde, lam=10.0, auto=True):
    """Primal ridge with closed-form GCV lambda selection (training data only)."""
    N, m = A_hat.shape
    mu_a = A_hat.mean(dim=0, keepdim=True)
    A_c = A_hat - mu_a
    z_mean = Z_tilde.mean(dim=0, keepdim=True)
    Z_c = Z_tilde - z_mean
    G = A_c.T @ A_c
    AtZ = A_c.T @ Z_c
    if auto and N > m + 5:
        evals, evecs = torch.linalg.eigh(G)
        evals = torch.clamp(evals, min=0.0)
        VtZ = evecs.T @ AtZ
        z_ss = float((Z_c * Z_c).sum().item())
        best_gcv, best_W = float("inf"), None
        for l_cand in LAM_GRID_PRIMAL:
            W_c = evecs @ ((1.0 / (evals + l_cand)).unsqueeze(1) * VtZ)
            rss = max(z_ss - 2.0 * float((W_c * AtZ).sum().item())
                      + float((W_c * (G @ W_c)).sum().item()), 1e-12)
            df = float((evals / (evals + l_cand)).sum().item())
            denom = max(1.0 - df / max(N, 1), 1e-4)
            gcv = rss / (denom * denom)
            if gcv < best_gcv:
                best_gcv, best_W = gcv, W_c
        W = best_W
    else:
        W = safe_solve(G + lam * torch.eye(m, device=A_hat.device, dtype=A_hat.dtype), AtZ)
    return {"mode": "primal", "W": W, "mu_a": mu_a, "z_mean": z_mean}


def dual_ridge_loocv(A_hat, Z_tilde, lam=10.0, kernel="linear", gamma=None, auto=True):
    """Dual kernel ridge (N < m). Linear kernel reproduces primal solution exactly
    (push-through identity); RBF adds RKHS expressivity. Hyper-parameters selected by
    closed-form leave-one-out cross-validation on training data only."""
    N, m = A_hat.shape
    mu_a = A_hat.mean(dim=0, keepdim=True)
    A_c = A_hat - mu_a
    z_mean = Z_tilde.mean(dim=0, keepdim=True)
    Z_c = Z_tilde - z_mean
    if kernel == "rbf":
        A_n = _l2_normalize_rows(A_c)
        a2 = (A_n * A_n).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(a2 + a2.T - 2.0 * (A_n @ A_n.T), min=0.0)
        g_base = estimate_rbf_gamma(A_n) if gamma is None else gamma
        K = torch.exp(-g_base * dist2)
    else:
        A_n, g_base = None, None
        K = A_c @ A_c.T
    if auto and N >= 4:
        evals, evecs = torch.linalg.eigh(K)
        evals = torch.clamp(evals, min=0.0)
        VtZ = evecs.T @ Z_c
        best_loo, best_alpha = float("inf"), None
        for l_cand in LAM_GRID_DUAL:
            inv_d = 1.0 / (evals + l_cand)
            alpha_c = evecs @ (inv_d.unsqueeze(1) * VtZ)
            H_diag = ((evecs * evecs) @ inv_d).clamp(min=1e-8)
            loo_err = float(((alpha_c / H_diag.unsqueeze(1)) ** 2).mean().item())
            if loo_err < best_loo:
                best_loo, best_alpha = loo_err, alpha_c
        alpha = best_alpha
    else:
        alpha = safe_solve(K + lam * torch.eye(N, device=A_hat.device, dtype=A_hat.dtype), Z_c)
    if kernel == "rbf":
        return {"mode": "dual_rbf", "alpha": alpha, "support": A_n, "gamma": g_base,
                "mu_a": mu_a, "z_mean": z_mean}
    W = A_c.T @ alpha
    return {"mode": "dual_lin", "W": W, "mu_a": mu_a, "z_mean": z_mean}


def estimate_rbf_gamma(A_c):
    n = A_c.shape[0]
    if n > 400:
        idx = torch.linspace(0, n - 1, 400, dtype=torch.long)
        sub = A_c[idx]
    else:
        sub = A_c
    a2 = (sub * sub).sum(dim=1, keepdim=True)
    dist2 = torch.clamp(a2 + a2.T - 2.0 * (sub @ sub.T), min=0.0)
    vals = dist2[dist2 > 1e-9]
    if vals.numel() == 0:
        return 1.0 / max(A_c.shape[1], 1)
    return 1.0 / max(float(torch.median(vals).item()), 1e-6)


def nystrom_rbf_head(A_hat, Z_tilde, lam=1.0, auto=True, M_max=1500):
    """Nystrom RBF head for N >= m with kernel expressivity (M <= 1500 centres)."""
    N, m = A_hat.shape
    mu_a = A_hat.mean(dim=0, keepdim=True)
    A_c = A_hat - mu_a
    z_mean = Z_tilde.mean(dim=0, keepdim=True)
    Z_c = Z_tilde - z_mean
    A_n = _l2_normalize_rows(A_c)
    M = min(N, M_max)
    g_perm = torch.Generator().manual_seed(42)
    l_idx = torch.randperm(N, generator=g_perm)[:M].to(A_hat.device)
    C = A_n[l_idx]
    g_base = estimate_rbf_gamma(A_n)
    gammas = [g_base * s for s in (0.5, 1.0, 2.0)] if auto else [g_base]
    lams = (0.01, 0.1, 1.0, 10.0, 50.0) if auto else (lam,)
    c2 = (C * C).sum(dim=1, keepdim=True)
    dist2_cc = torch.clamp(c2 + c2.T - 2.0 * (C @ C.T), min=0.0)
    a2_full = (A_n * A_n).sum(dim=1, keepdim=True)
    dist2_XC = torch.clamp(a2_full + c2.T - 2.0 * (A_n @ C.T), min=0.0)
    best_gcv, best_sol = float("inf"), None
    for g_cand in gammas:
        K_cc = torch.exp(-g_cand * dist2_cc)
        evals_c, evecs_c = torch.linalg.eigh(K_cc + 1e-4 * torch.eye(M, device=A_hat.device, dtype=A_hat.dtype))
        evals_c = torch.clamp(evals_c, min=1e-5)
        K_inv_sqrt = (evecs_c / torch.sqrt(evals_c).unsqueeze(0)) @ evecs_c.T
        Phi = torch.exp(-g_cand * dist2_XC) @ K_inv_sqrt  # (N, M)
        Gp = Phi.T @ Phi
        PtZ = Phi.T @ Z_c
        evals_p, evecs_p = torch.linalg.eigh(Gp)
        evals_p = torch.clamp(evals_p, min=0.0)
        Vp_Z = evecs_p.T @ PtZ
        z_ss = float((Z_c * Z_c).sum().item())
        for l_cand in lams:
            W_p = evecs_p @ ((1.0 / (evals_p + l_cand)).unsqueeze(1) * Vp_Z)
            rss = max(z_ss - 2.0 * float((W_p * PtZ).sum().item())
                      + float((W_p * (Gp @ W_p)).sum().item()), 1e-12)
            df = float((evals_p / (evals_p + l_cand)).sum().item())
            gcv = rss / (max(1.0 - df / max(N, 1), 1e-4) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_sol = (K_inv_sqrt @ W_p, g_cand)
    beta, g_opt = best_sol
    return {"mode": "nystrom_rbf", "beta": beta, "support": C, "gamma": g_opt,
            "mu_a": mu_a, "z_mean": z_mean}


def solve_adaptive(A_hat, Z_tilde, lam=10.0, kernel="linear", auto=True, nystrom_limit=1500):
    """Adaptive Solver Switch (exact primal-dual equivalence for the linear kernel)."""
    N, m = A_hat.shape
    if N < m:
        return dual_ridge_loocv(A_hat, Z_tilde, lam=lam, kernel=kernel, auto=auto)
    if kernel == "rbf" and N <= 4 * nystrom_limit:
        return nystrom_rbf_head(A_hat, Z_tilde, lam=lam, auto=auto, M_max=nystrom_limit)
    return primal_ridge_gcv(A_hat, Z_tilde, lam=lam, auto=auto)


def forward_adaptive(A_hat, solver):
    A_c = A_hat - solver["mu_a"]
    mode = solver["mode"]
    if mode == "dual_rbf":
        A_n = _l2_normalize_rows(A_c)
        sup = solver["support"]
        s2 = (sup * sup).sum(dim=1, keepdim=True).T
        a2 = (A_n * A_n).sum(dim=1, keepdim=True)
        d2 = torch.clamp(a2 + s2 - 2.0 * (A_n @ sup.T), min=0.0)
        return torch.exp(-solver["gamma"] * d2) @ solver["alpha"] + solver["z_mean"]
    if mode == "nystrom_rbf":
        A_n = _l2_normalize_rows(A_c)
        sup = solver["support"]
        c2 = (sup * sup).sum(dim=1, keepdim=True).T
        a2 = (A_n * A_n).sum(dim=1, keepdim=True)
        d2 = torch.clamp(a2 + c2 - 2.0 * (A_n @ sup.T), min=0.0)
        return torch.exp(-solver["gamma"] * d2) @ solver["beta"] + solver["z_mean"]
    return A_c @ solver["W"] + solver["z_mean"]


# ---------------------------------------------------------------------------
# 4. STREAMING RLS (Sherman-Morrison rank-1 updates)
# ---------------------------------------------------------------------------
class StreamingRLS:
    """Exact streaming RLS over the primal-ridge layer solution (beta=1)."""

    def __init__(self, A_hat, Z_tilde, lam=1.0):
        N, m = A_hat.shape
        self.mu_a = A_hat.mean(dim=0, keepdim=True)
        self.z_mean = Z_tilde.mean(dim=0, keepdim=True)
        A_c = A_hat - self.mu_a
        Z_c = Z_tilde - self.z_mean
        G = A_c.T @ A_c + lam * torch.eye(m, device=A_hat.device, dtype=A_hat.dtype)
        self.P = torch.linalg.inv(G)
        self.W = self.P @ (A_c.T @ Z_c)

    @torch.no_grad()
    def update(self, a_row, z_row):
        """a_row: (m,), z_row: (k,) — one new observation. O(m^2 + m k)."""
        a = (a_row.unsqueeze(0) - self.mu_a).squeeze(0)
        z = (z_row.unsqueeze(0) - self.z_mean).squeeze(0)
        Pa = self.P @ a
        denom = 1.0 + float(a @ Pa)
        k_gain = Pa / denom
        self.P = self.P - torch.outer(k_gain, Pa)
        self.W = self.W + torch.outer(k_gain, z - self.W.T @ a)

    def predict(self, A_hat):
        return (A_hat - self.mu_a) @ self.W + self.z_mean


# ---------------------------------------------------------------------------
# 5. EXACT INVERTIBLE LOCAL READOUT
# ---------------------------------------------------------------------------
def exact_readout(Z, A_hat, Q, U, shift=0.0, delta=1e-3, label_gain=1.0):
    """Y_hat_l = artanh(clip((Z - shift - tanh(A_hat Q)) / rho)) U^+."""
    R = (Z - shift - torch.tanh(A_hat @ Q)) / max(float(label_gain), 1e-6)
    R = torch.clamp(R, -1 + delta, 1 - delta)
    return torch.atanh(R) @ torch.linalg.pinv(U)
