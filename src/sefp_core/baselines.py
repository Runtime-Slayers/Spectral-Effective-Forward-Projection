"""BP, Local Supervision (LS), and ELM baselines for Spectral-Effective Forward Projection.

Implements:
  - Backpropagation (BP) baselines across MLP, 1D-CNN, 2D-CNN, and 2D-ViT,
    supporting single runs, E-seed ensembling, and train-val-only small-data tuning.
  - Greedy Layer-wise Local Supervision (LS) [Nokland & Eidnes 2019], where each
    hidden block is trained with an independent local classifier and detached from
    downstream gradients.
  - Kernel ELM (K-ELM) and Hierarchical ELM (H-ELM) closed-form baselines
    [Huang et al. 2012; Tang et al. 2016].
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
from .core import compute_metrics, set_seed


class MLPBP(nn.Module):
    def __init__(self, in_d, out_d, hidden=(1000, 1000, 1000)):
        super().__init__()
        dims = [in_d] + list(hidden) + [out_d]
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, x):
        for fc in self.fcs[:-1]:
            x = torch.relu(fc(x))
        return self.fcs[-1](x)


class Conv1dBP(nn.Module):
    def __init__(self, in_c, seq_len, out_d, hidden_dim=32, n_blocks=4):
        super().__init__()
        dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        mods = []
        cur_c = in_c
        for i, c_out in enumerate(dims):
            stride = 2 - ((i + 1) % 2)
            mods.append(nn.Conv1d(cur_c, c_out, kernel_size=3, stride=stride, padding=1))
            mods.append(nn.BatchNorm1d(c_out))
            mods.append(nn.ReLU())
            cur_c = c_out
        self.conv = nn.Sequential(*mods)
        self.fc = nn.Linear(cur_c, out_d)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=2))


class Conv2dBP(nn.Module):
    def __init__(self, in_c, out_d, hidden_dim=16, n_blocks=4):
        super().__init__()
        dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        mods = []
        cur_c = in_c
        for i, c_out in enumerate(dims):
            stride = 2 - ((i + 1) % 2)
            mods.append(nn.Conv2d(cur_c, c_out, kernel_size=3, stride=stride, padding=1))
            mods.append(nn.BatchNorm2d(c_out))
            mods.append(nn.ReLU())
            cur_c = c_out
        self.conv = nn.Sequential(*mods)
        self.fc = nn.Linear(cur_c, out_d)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=(2, 3)))


class ViTBP(nn.Module):
    """2D Vision Transformer matching train_vit_fp geometry (patch 4x4, L=4, H=8, d=64)."""

    def __init__(self, img_h, img_w, in_c, out_d, patch_size=4, embed_dim=64,
                 num_heads=8, n_layers=4, mlp_dim=64):
        super().__init__()
        self.patch_size = patch_size
        n_patches = (img_h // patch_size) * (img_w // patch_size)
        d_patch = patch_size * patch_size * in_c
        self.patch_proj = nn.Linear(d_patch, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, embed_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
            dropout=0.1, activation="relu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, out_d)

    def forward(self, x):
        # x: (N, H, W, C)
        N, H, W, C = x.shape
        p = self.patch_size
        patches = x.reshape(N, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
        tokens = patches.reshape(N, (H // p) * (W // p), p * p * C)
        h = torch.relu(self.patch_proj(tokens)) + self.pos_emb
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.head(h)


def _get_device(X_tr=None):
    if X_tr is not None and X_tr.device.type == "cuda":
        return X_tr.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _predict_batched(model, Xm, batch_size=256):
    outs = []
    model.eval()
    with torch.no_grad():
        for vs in range(0, Xm.shape[0], batch_size):
            outs.append(model(Xm[vs:vs + batch_size]).detach().cpu())
    return torch.cat(outs, dim=0)


def _make_loss(Y_tr, weighted=False):
    if not weighted:
        return nn.BCEWithLogitsLoss()
    pos = Y_tr.sum(dim=0).clamp(min=1.0)
    neg = (Y_tr.shape[0] - pos).clamp(min=1.0)
    pw = (neg / pos).clamp(max=10.0)
    return nn.BCEWithLogitsLoss(pos_weight=pw)


def _train_bp(model, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, lr=1e-3, patience=5,
              max_epochs=40, batch_size=128, weight_decay=0.0, weighted=False,
              return_logits=False):
    dev = _get_device(X_tr)
    model = model.to(dev)
    X_tr_d, Y_tr_d = X_tr.to(dev), Y_tr.to(dev)
    X_va_d, Y_va_d = X_va.to(dev), Y_va.to(dev)
    X_te_d = X_te.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = _make_loss(Y_tr_d, weighted=weighted)
    best_va, best_state, bad, ep = float("inf"), None, 0, max_epochs
    N = X_tr_d.shape[0]
    bs = min(batch_size, max(8, N))
    _sync(dev)
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = X_tr_d[idx], Y_tr_d[idx]
            if xb.shape[0] == 1 and any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules()):
                continue
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_sum, va_n = 0.0, 0
            for vs in range(0, X_va_d.shape[0], 256):
                xb, yb = X_va_d[vs:vs + 256], Y_va_d[vs:vs + 256]
                va_sum += float(lossf(model(xb), yb).item()) * xb.shape[0]
                va_n += xb.shape[0]
            va_loss = va_sum / max(va_n, 1)
        sched.step(va_loss)
        if va_loss < best_va - 1e-5:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                ep = epoch + 1
                break
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    _sync(dev)
    train_time = time.perf_counter() - t0
    logits_te = _predict_batched(model, X_te_d)
    logits_tr = _predict_batched(model, X_tr_d[:4096])
    logits_va = _predict_batched(model, X_va_d)
    tr_m = compute_metrics(logits_tr.numpy(), Y_tr[:4096].cpu())
    te_m = compute_metrics(logits_te.numpy(), Y_te.cpu())
    if return_logits:
        return tr_m, te_m, train_time, ep, logits_va, logits_te
    return tr_m, te_m, train_time, ep


def _run_ensemble_bp(build_fn, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, ensemble_E=1, seed=0, **kw):
    if ensemble_E == 1:
        set_seed(seed)
        return _train_bp(build_fn(), X_tr, Y_tr, X_va, Y_va, X_te, Y_te, **kw)
    t0 = time.perf_counter()
    logits_sum = None
    tr_last, ep_sum = None, 0
    for e in range(ensemble_E):
        set_seed(seed * 100 + e)
        tr_m, _, _, ep, _, l_te = _train_bp(
            build_fn(), X_tr, Y_tr, X_va, Y_va, X_te, Y_te, return_logits=True, **kw
        )
        logits_sum = l_te if logits_sum is None else logits_sum + l_te
        tr_last = tr_m
        ep_sum += ep
    dt = time.perf_counter() - t0
    te_m = compute_metrics((logits_sum / ensemble_E).numpy(), Y_te.cpu())
    return tr_last, te_m, dt, ep_sum / ensemble_E


def bp_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden=(1000, 1000, 1000), lr=1e-3,
           patience=5, max_epochs=40, batch_size=128, seed=0, weight_decay=0.0,
           weighted=False, ensemble_E=1):
    return _run_ensemble_bp(
        lambda: MLPBP(X_tr.shape[1], Y_tr.shape[1], hidden),
        X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
        ensemble_E=ensemble_E, seed=seed, lr=lr, patience=patience,
        max_epochs=max_epochs, batch_size=batch_size, weight_decay=weight_decay,
        weighted=weighted,
    )


def bp_conv1d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=32, n_blocks=4, lr=1e-3,
              patience=4, max_epochs=25, batch_size=128, seed=0, weight_decay=0.0,
              weighted=False, ensemble_E=1):
    xt, xvt, xet = X_tr.permute(0, 2, 1), X_va.permute(0, 2, 1), X_te.permute(0, 2, 1)
    return _run_ensemble_bp(
        lambda: Conv1dBP(X_tr.shape[2], X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks),
        xt, Y_tr, xvt, Y_va, xet, Y_te,
        ensemble_E=ensemble_E, seed=seed, lr=lr, patience=patience,
        max_epochs=max_epochs, batch_size=batch_size, weight_decay=weight_decay,
        weighted=weighted,
    )


def bp_conv2d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=16, n_blocks=4, lr=1e-3,
              patience=5, max_epochs=30, batch_size=128, seed=0, channels_last=True,
              weight_decay=0.0, weighted=False, ensemble_E=1):
    if not channels_last:
        X_tr = X_tr.permute(0, 3, 1, 2)
        X_va = X_va.permute(0, 3, 1, 2)
        X_te = X_te.permute(0, 3, 1, 2)
    return _run_ensemble_bp(
        lambda: Conv2dBP(X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks),
        X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
        ensemble_E=ensemble_E, seed=seed, lr=lr, patience=patience,
        max_epochs=max_epochs, batch_size=batch_size, weight_decay=weight_decay,
        weighted=weighted,
    )


def bp_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, patch_size=4, embed_dim=64, num_heads=8,
           n_layers=4, mlp_dim=64, lr=1e-3, patience=5, max_epochs=30, batch_size=128,
           seed=0, weight_decay=1e-4, weighted=False, ensemble_E=1):
    _, H, W, C = X_tr.shape
    return _run_ensemble_bp(
        lambda: ViTBP(H, W, C, Y_tr.shape[1], patch_size, embed_dim, num_heads, n_layers, mlp_dim),
        X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
        ensemble_E=ensemble_E, seed=seed, lr=lr, patience=patience,
        max_epochs=max_epochs, batch_size=batch_size, weight_decay=weight_decay,
        weighted=weighted,
    )


def bp_conv2d_tuned(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=16, n_blocks=4,
                    seed=0, channels_last=True, ensemble_E=1):
    """Validation-tuned BP baseline for small or imbalanced imaging sets (no test leakage)."""
    if not channels_last:
        X_tr = X_tr.permute(0, 3, 1, 2)
        X_va = X_va.permute(0, 3, 1, 2)
        X_te = X_te.permute(0, 3, 1, 2)
    N = X_tr.shape[0]
    bs = 128 if N > 1000 else min(32, max(16, N // 8))
    ep_cap = 30 if N > 1000 else 60
    pat = 6 if N > 1000 else 12
    grid = ((3e-4, False), (1e-3, False), (1e-3, True)) if N > 1000 else (
        (lr, w) for lr in (3e-4, 1e-3) for w in (False, True)
    )
    best_val_score, best_cfg, best_res = -1.0, (3e-4, 1e-4, True), None
    t0 = time.perf_counter()
    for lr, weighted in grid:
        set_seed(seed)
        tr_m, te_m, _, ep, l_va, _ = _train_bp(
            Conv2dBP(X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks),
            X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
            lr=lr, patience=pat, max_epochs=ep_cap, batch_size=bs,
            weight_decay=1e-4, weighted=weighted, return_logits=True,
        )
        mv = compute_metrics(l_va.numpy(), Y_va.cpu())
        sc = mv["auc"] + mv["acc"]
        if sc > best_val_score:
            best_val_score = sc
            best_cfg = (lr, 1e-4, weighted)
            best_res = (tr_m, te_m, ep)
    if ensemble_E == 1 and best_res is not None:
        return best_res[0], best_res[1], time.perf_counter() - t0, best_res[2]
    lr_opt, wd_opt, w_opt = best_cfg
    tr_m, te_m, _, ep = _run_ensemble_bp(
        lambda: Conv2dBP(X_tr.shape[1], Y_tr.shape[1], hidden_dim, n_blocks),
        X_tr, Y_tr, X_va, Y_va, X_te, Y_te,
        ensemble_E=ensemble_E, seed=seed, lr=lr_opt, patience=pat,
        max_epochs=ep_cap, batch_size=bs, weight_decay=wd_opt, weighted=w_opt,
    )
    return tr_m, te_m, time.perf_counter() - t0, ep


# ---------------------------------------------------------------------------
# Local Supervision (LS) baselines [Nokland & Eidnes 2019; O'Shea & Rajendran 2026]
# ---------------------------------------------------------------------------
def _train_local_block(feat_fn, aux_head, X_tr, Y_tr, X_va, Y_va, lr=1e-3,
                       patience=5, max_epochs=30, batch_size=128):
    dev = _get_device(X_tr)
    feat_fn = feat_fn.to(dev); aux_head = aux_head.to(dev)
    X_tr, Y_tr = X_tr.to(dev), Y_tr.to(dev)
    X_va, Y_va = X_va.to(dev), Y_va.to(dev)
    params = list(feat_fn.parameters()) + list(aux_head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    N = X_tr.shape[0]
    bs = min(batch_size, max(8, N))
    best_va, bad = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in feat_fn.state_dict().items()}
    for _ in range(max_epochs):
        feat_fn.train(); aux_head.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb, yb = X_tr[idx], Y_tr[idx]
            if xb.shape[0] == 1 and any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in feat_fn.modules()):
                continue
            opt.zero_grad()
            h = feat_fn(xb)
            if h.ndim == 3:
                p = h.mean(dim=2)
            elif h.ndim == 4:
                p = h.mean(dim=(2, 3))
            else:
                p = h
            loss = lossf(aux_head(p), yb)
            loss.backward()
            opt.step()
        feat_fn.eval(); aux_head.eval()
        with torch.no_grad():
            va_sum, va_n = 0.0, 0
            for vs in range(0, X_va.shape[0], 256):
                xb, yb = X_va[vs:vs + 256], Y_va[vs:vs + 256]
                h = feat_fn(xb)
                p = h.mean(dim=2) if h.ndim == 3 else (h.mean(dim=(2, 3)) if h.ndim == 4 else h)
                va_sum += float(lossf(aux_head(p), yb).item()) * xb.shape[0]
                va_n += xb.shape[0]
            va_loss = va_sum / max(va_n, 1)
        if va_loss < best_va - 1e-5:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in feat_fn.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    feat_fn.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    feat_fn.eval()
    return feat_fn


@torch.no_grad()
def _forward_batched_feat(mod, X, batch_size=256):
    mod.eval()
    dev = next(mod.parameters()).device
    return torch.cat([mod(X[s:s + batch_size].to(dev)).detach().cpu() for s in range(0, X.shape[0], batch_size)], dim=0)


def ls_mlp(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden=(1000, 1000, 1000), lr=1e-3,
           patience=5, max_epochs=30, batch_size=128, seed=0):
    set_seed(seed)
    t0 = time.perf_counter()
    Htr, Hva, Hte = X_tr, X_va, X_te
    n_cls = Y_tr.shape[1]
    for hdim in hidden:
        blk = nn.Sequential(nn.Linear(Htr.shape[1], hdim), nn.ReLU())
        aux = nn.Linear(hdim, n_cls)
        _train_local_block(blk, aux, Htr, Y_tr, Hva, Y_va, lr, patience, max_epochs, batch_size)
        Htr = _forward_batched_feat(blk, Htr)
        Hva = _forward_batched_feat(blk, Hva)
        Hte = _forward_batched_feat(blk, Hte)
    head = nn.Linear(Htr.shape[1], n_cls)
    _, te_m, _, ep = _train_bp(head, Htr, Y_tr, Hva, Y_va, Hte, Y_te, lr=lr,
                               patience=patience, max_epochs=max_epochs, batch_size=batch_size)
    return te_m, time.perf_counter() - t0, ep


def ls_conv1d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=32, n_blocks=4, lr=1e-3,
              patience=4, max_epochs=20, batch_size=128, seed=0):
    set_seed(seed)
    t0 = time.perf_counter()
    Htr, Hva, Hte = X_tr.permute(0, 2, 1), X_va.permute(0, 2, 1), X_te.permute(0, 2, 1)
    n_cls = Y_tr.shape[1]
    dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
    cur_c = Htr.shape[1]
    for i, c_out in enumerate(dims):
        stride = 2 - ((i + 1) % 2)
        blk = nn.Sequential(nn.Conv1d(cur_c, c_out, kernel_size=3, stride=stride, padding=1),
                            nn.BatchNorm1d(c_out), nn.ReLU())
        aux = nn.Linear(c_out, n_cls)
        _train_local_block(blk, aux, Htr, Y_tr, Hva, Y_va, lr, patience, max_epochs, batch_size)
        Htr = _forward_batched_feat(blk, Htr)
        Hva = _forward_batched_feat(blk, Hva)
        Hte = _forward_batched_feat(blk, Hte)
        cur_c = c_out
    head = nn.Linear(cur_c, n_cls)
    _, te_m, _, ep = _train_bp(head, Htr.mean(dim=2), Y_tr, Hva.mean(dim=2), Y_va,
                               Hte.mean(dim=2), Y_te, lr=lr, patience=patience,
                               max_epochs=max_epochs, batch_size=batch_size)
    return te_m, time.perf_counter() - t0, ep


def ls_conv2d(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, hidden_dim=16, n_blocks=4, lr=1e-3,
              patience=5, max_epochs=25, batch_size=128, seed=0, channels_last=False):
    set_seed(seed)
    t0 = time.perf_counter()
    if not channels_last:
        Htr = X_tr.permute(0, 3, 1, 2)
        Hva = X_va.permute(0, 3, 1, 2)
        Hte = X_te.permute(0, 3, 1, 2)
    else:
        Htr, Hva, Hte = X_tr, X_va, X_te
    n_cls = Y_tr.shape[1]
    dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
    cur_c = Htr.shape[1]
    bs = min(batch_size, max(16, Htr.shape[0] // 8))
    for i, c_out in enumerate(dims):
        stride = 2 - ((i + 1) % 2)
        blk = nn.Sequential(nn.Conv2d(cur_c, c_out, kernel_size=3, stride=stride, padding=1),
                            nn.BatchNorm2d(c_out), nn.ReLU())
        aux = nn.Linear(c_out, n_cls)
        _train_local_block(blk, aux, Htr, Y_tr, Hva, Y_va, lr, patience, max_epochs, bs)
        Htr = _forward_batched_feat(blk, Htr, batch_size=128)
        Hva = _forward_batched_feat(blk, Hva, batch_size=128)
        Hte = _forward_batched_feat(blk, Hte, batch_size=128)
        cur_c = c_out
    head = nn.Linear(cur_c, n_cls)
    _, te_m, _, ep = _train_bp(head, Htr.mean(dim=(2, 3)), Y_tr, Hva.mean(dim=(2, 3)),
                               Y_va, Hte.mean(dim=(2, 3)), Y_te, lr=lr, patience=patience,
                               max_epochs=max_epochs, batch_size=bs)
    return te_m, time.perf_counter() - t0, ep


def ls_vit(X_tr, Y_tr, X_va, Y_va, X_te, Y_te, patch_size=4, embed_dim=64, num_heads=8,
           n_layers=4, mlp_dim=64, lr=1e-3, patience=5, max_epochs=25, batch_size=128, seed=0):
    """Block-wise Local Supervision for 2D-ViT."""
    set_seed(seed)
    t0 = time.perf_counter()
    _, H, W, C = X_tr.shape
    p = patch_size
    n_cls = Y_tr.shape[1]

    def _patches(x):
        N_x = x.shape[0]
        pt = x.reshape(N_x, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
        return pt.reshape(N_x, (H // p) * (W // p), p * p * C)

    Ptr, Pva, Pte = _patches(X_tr), _patches(X_va), _patches(X_te)

    class _PatchBlk(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(Ptr.shape[-1], embed_dim)
        def forward(self, x):
            return torch.relu(self.proj(x))

    class _MeanEncBlk(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
                dropout=0.1, activation="relu", batch_first=True, norm_first=True,
            )
        def forward(self, x):
            return self.enc(x)

    def _train_tok_blk(blk, tr_x, va_x):
        dev = _get_device(tr_x)
        blk = blk.to(dev)
        aux = nn.Linear(embed_dim, n_cls).to(dev)
        tr_xd, Y_trd = tr_x.to(dev), Y_tr.to(dev)
        va_xd, Y_vad = va_x.to(dev), Y_va.to(dev)
        opt = torch.optim.Adam(list(blk.parameters()) + list(aux.parameters()), lr=lr)
        lossf = nn.BCEWithLogitsLoss()
        best_va, bad = float("inf"), 0
        best_st = {k: v.detach().cpu().clone() for k, v in blk.state_dict().items()}
        bs = min(batch_size, max(16, tr_xd.shape[0] // 8))
        for _ in range(max_epochs):
            blk.train(); aux.train()
            perm = torch.randperm(tr_xd.shape[0], device=dev)
            for s in range(0, tr_xd.shape[0], bs):
                idx = perm[s:s + bs]
                opt.zero_grad()
                loss = lossf(aux(blk(tr_xd[idx]).mean(dim=1)), Y_trd[idx])
                loss.backward()
                opt.step()
            blk.eval(); aux.eval()
            with torch.no_grad():
                vsum, vn = 0.0, 0
                for s in range(0, va_xd.shape[0], 256):
                    xb = va_xd[s:s + 256]
                    vsum += float(lossf(aux(blk(xb).mean(dim=1)), Y_vad[s:s + 256]).item()) * xb.shape[0]
                    vn += xb.shape[0]
                vl = vsum / max(vn, 1)
            if vl < best_va - 1e-5:
                best_va, bad = vl, 0
                best_st = {k: v.detach().cpu().clone() for k, v in blk.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        blk.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
        return blk

    eblk = _train_tok_blk(_PatchBlk(), Ptr, Pva)
    Htr, Hva, Hte = _forward_batched_feat(eblk, Ptr), _forward_batched_feat(eblk, Pva), _forward_batched_feat(eblk, Pte)
    for _ in range(n_layers):
        tblk = _train_tok_blk(_MeanEncBlk(), Htr, Hva)
        Htr = _forward_batched_feat(tblk, Htr)
        Hva = _forward_batched_feat(tblk, Hva)
        Hte = _forward_batched_feat(tblk, Hte)
    head = nn.Linear(embed_dim, n_cls)
    _, te_m, _, ep = _train_bp(head, Htr.mean(dim=1), Y_tr, Hva.mean(dim=1), Y_va,
                               Hte.mean(dim=1), Y_te, lr=lr, patience=patience,
                               max_epochs=max_epochs, batch_size=batch_size)
    return te_m, time.perf_counter() - t0, ep


# ---------------------------------------------------------------------------
# Extreme Learning Machine (ELM / H-ELM / Kernel ELM) closed-form baselines
# ---------------------------------------------------------------------------
def elm_mlp(X_tr, Y_tr, X_te, Y_te, hidden=(1000, 1000, 1000), kernel=False, seed=0):
    """Standard / Hierarchical random-hidden ELM or RBF Kernel ELM (closed form)."""
    set_seed(seed)
    t0 = time.perf_counter()
    from .core import concat_ones, dual_ridge_loocv, primal_ridge_gcv, forward_adaptive, solve_adaptive
    dev = _get_device(X_tr)
    A_tr, A_te = X_tr.to(dev), X_te.to(dev)
    Y_trd = Y_tr.to(dev)
    for h_dim in hidden:
        m = A_tr.shape[1] + 1
        W = (torch.randn(m, h_dim) / math.sqrt(max(m, 1))).to(dev)
        A_tr = torch.relu(concat_ones(A_tr) @ W)
        A_te = torch.relu(concat_ones(A_te) @ W)
    # Standard ELM fits only the output weights with ridge regression (no hidden target synthesis)
    ktype = "rbf" if kernel else "linear"
    solver = solve_adaptive(A_tr, 2.0 * Y_trd - 1.0, lam=1.0, kernel=ktype, auto=True)
    logits = forward_adaptive(A_te, solver)
    _sync(dev)
    return compute_metrics(logits.detach().cpu().numpy(), Y_te.cpu()), time.perf_counter() - t0
