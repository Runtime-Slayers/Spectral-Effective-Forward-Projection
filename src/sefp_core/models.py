"""
SE-FP Core — FP-family models (MLP / 1D-CNN / 2D-CNN / ViT).
Methods: 'base' (base FP), 'rf' (random features), 'fk' (adaptive Forward Projection).
All closed-form, feedback-free, single forward pass.
"""
import math, time
import torch
from .core import (Conditioner, apply_zca, compute_metrics, concat_ones, exact_readout,
                   fit_zca, fit_zca_from_cov, forward_adaptive, layernorm_apply,
                   make_Q, make_U, safe_solve, set_seed, solve_adaptive, synthesize_targets)


def _sync(x):
    if torch.is_tensor(x) and x.device.type == "cuda":
        torch.cuda.synchronize(x.device)


def _fit_head_conditioner(pool_tr, cond_mode):
    """Condition CNN pooled head features on train split and return (A_out, transform_fn)."""
    if cond_mode == "ln":
        return layernorm_apply(pool_tr), layernorm_apply
    if cond_mode == "fs":
        mu = pool_tr.mean(dim=0, keepdim=True)
        sd = pool_tr.std(dim=0, unbiased=False, keepdim=True) + 1e-2
        return (pool_tr - mu) / sd, lambda x: (x - mu) / sd
    if cond_mode == "zca":
        mu, inv = fit_zca(pool_tr)
        return apply_zca(pool_tr, mu, inv), lambda x: apply_zca(x, mu, inv)
    return pool_tr, lambda x: x


# ---------------------------------------------------------------------------
# MLP family
# ---------------------------------------------------------------------------
def train_mlp_fp(X_tr, Y_tr, X_te, Y_te, method="fk", hidden_dims=(1000, 1000, 1000),
                 activation="relu", reg_factor=10.0, cond_mode="ln", g="tanh",
                 label_gain=1.0, orthogonal_qu=False, auto_layers=True, head_kernel="linear",
                 head_auto=True, ensemble_E=1, seed=0, shift_relu=0.0, rgt_gamma=0.0,
                 return_readouts=False, return_members=False):
    _sync(X_tr)
    t0 = time.perf_counter()
    act = torch.relu
    logits_te_sum = None
    readouts_all = None
    member_logits, member_times = [], []
    for e in range(ensemble_E):
        _sync(X_tr)
        te0 = time.perf_counter()
        eseed = seed * 100 + e
        set_seed(eseed)
        res = _mlp_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dims, activation,
                          reg_factor, cond_mode, g, label_gain, orthogonal_qu,
                          auto_layers, head_kernel, head_auto, eseed, shift_relu,
                          rgt_gamma, return_readouts)
        lh_tr, lh_te, readouts = res
        _sync(X_tr)
        member_logits.append(lh_te)
        member_times.append(time.perf_counter() - te0)
        logits_te_sum = lh_te if logits_te_sum is None else logits_te_sum + lh_te
        if readouts is not None:
            readouts_all = readouts
    train_time = time.perf_counter() - t0
    if return_members:
        return logits_te_sum, train_time, readouts_all, (member_logits, member_times)
    if readouts_all is not None:
        return logits_te_sum, train_time, readouts_all
    return logits_te_sum, train_time, None


def _mlp_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dims, activation, reg_factor,
                cond_mode, g, label_gain, orthogonal_qu, auto_layers, head_kernel,
                head_auto, seed, shift_relu, rgt_gamma, return_readouts):
    dev = X_tr.device
    with torch.no_grad():
        act = torch.relu if activation == "relu" else torch.sigmoid
        A, A_te = X_tr.clone(), X_te.clone()
        Y = Y_tr.to(dev)
        readouts = [] if return_readouts else None
        Y_res = Y  # residual-guided targets start from full labels
        for h_dim in hidden_dims:
            if method == "base":
                A_in, A_te_in = concat_ones(A), concat_ones(A_te)
                m = A_in.shape[1]
                Q = torch.randn((m, h_dim)).to(dev)
                U = torch.randn((Y.shape[1], h_dim)).to(dev)
                Zt = torch.sign(A_in @ Q) + torch.sign(Y @ U)
                G = A_in.T @ A_in + reg_factor * torch.eye(m, device=dev, dtype=A_in.dtype)
                W = safe_solve(G, A_in.T @ Zt)
                Z, Z_te = A_in @ W, A_te_in @ W
                A, A_te = act(Z), act(Z_te)
            elif method == "rf":
                A_in, A_te_in = concat_ones(A), concat_ones(A_te)
                W = torch.randn((A_in.shape[1], h_dim)).to(dev)
                W = W / W.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                A, A_te = act(A_in @ W), act(A_te_in @ W)
            else:
                cond = Conditioner(cond_mode)
                if cond_mode in ("zca", "fs"):
                    cond.fit(A)
                A_hat, A_te_hat = cond(A), cond(A_te)
                m = A_hat.shape[1]
                Q = make_Q(m, h_dim, orthogonal=orthogonal_qu, device=dev)
                U = make_U(Y.shape[1], h_dim, gain=0.8, orthogonal=orthogonal_qu, device=dev)
                Zt, used_gain = synthesize_targets(
                    A_hat, Y_res, Q, U, g=g, label_gain=label_gain,
                    shift=shift_relu, return_gain=True,
                )
                solver = solve_adaptive(A_hat, Zt, lam=reg_factor, kernel="linear",
                                        auto=auto_layers)
                Z, Z_te = forward_adaptive(A_hat, solver), forward_adaptive(A_te_hat, solver)
                if return_readouts:
                    readouts.append(exact_readout(Z_te, A_te_hat, Q, U, shift=shift_relu,
                                                  label_gain=used_gain).cpu())
                if rgt_gamma > 0:
                    yh_tr = exact_readout(Z, A_hat, Q, U, shift=shift_relu, label_gain=used_gain)
                    probs_tr = torch.softmax(yh_tr, dim=-1)
                    Y_res = torch.clamp(Y_res - rgt_gamma * probs_tr, 0.0, 1.0)
                A, A_te = act(Z), act(Z_te)
        # Output head
        if method in ("base", "rf"):
            A_out, A_te_out = concat_ones(A), concat_ones(A_te)
            G = A_out.T @ A_out + 1.0 * torch.eye(A_out.shape[1], device=dev, dtype=A_out.dtype)
            W_o = safe_solve(G, A_out.T @ (2.0 * Y - 1.0))
            logits_te = A_te_out @ W_o
        else:
            cond_o = Conditioner(cond_mode)
            if cond_mode in ("zca", "fs"):
                cond_o.fit(A)
            if cond_mode == "raw":
                A_out, A_te_out = concat_ones(cond_o(A)), concat_ones(cond_o(A_te))
            else:
                A_out, A_te_out = cond_o(A), cond_o(A_te)
            solver = solve_adaptive(A_out, 2.0 * Y - 1.0, lam=1.0, kernel=head_kernel,
                                    auto=head_auto)
            logits_te = forward_adaptive(A_te_out, solver)
        return None, logits_te.cpu(), (readouts if return_readouts else None)


# ---------------------------------------------------------------------------
# 1D-CNN family (sequential datasets)
# ---------------------------------------------------------------------------
def train_conv1d_fp(X_tr, Y_tr, X_te, Y_te, method="fk", hidden_dim=32, n_blocks=4,
                    kernel_size=3, activation="relu", reg_factor=10.0, cond_mode="ln",
                    g="tanh", label_gain=1.0, orthogonal_qu=False, auto_layers=True,
                    head_kernel="linear", head_auto=True, multi_scale=True,
                    base_pooled=False, return_readouts=False,
                    ensemble_E=1, seed=0, batch_size=500, shift_relu=0.0,
                    return_members=False):
    """Exact 4-block pyramid [32,32,64,64,128,128,256,256], strides [1,2,1,2,1,2,1,2]."""
    _sync(X_tr)
    t0 = time.perf_counter()
    act = torch.relu
    logits_te_sum = None
    readouts_last = None
    member_logits, member_times = [], []
    for e in range(ensemble_E):
        _sync(X_tr)
        te0 = time.perf_counter()
        eseed = seed * 100 + e
        set_seed(eseed)
        out = _conv1d_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dim, n_blocks,
                             kernel_size, act, reg_factor, cond_mode, g, label_gain,
                             orthogonal_qu, auto_layers, head_kernel, head_auto,
                             multi_scale, base_pooled, return_readouts,
                             eseed, batch_size, shift_relu)
        if return_readouts:
            lh_te, readouts_last = out
        else:
            lh_te = out
        _sync(X_tr)
        member_logits.append(lh_te)
        member_times.append(time.perf_counter() - te0)
        logits_te_sum = lh_te if logits_te_sum is None else logits_te_sum + lh_te
    dt = time.perf_counter() - t0
    if return_members:
        return logits_te_sum, dt, (member_logits, member_times)
    if return_readouts:
        return logits_te_sum, dt, readouts_last
    return logits_te_sum, dt


def _conv1d_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dim, n_blocks, k, act,
                   reg_factor, cond_mode, g, label_gain, orthogonal_qu, auto_layers,
                   head_kernel, head_auto, multi_scale, base_pooled, return_readouts,
                   seed, batch_size, shift_relu):
    dev = X_tr.device
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        Y_tr_d = Y_tr.to(dev)
        Y_dev = Y_tr_d.unsqueeze(1)  # (N, 1, C) broadcasts over sequence tokens
        # store activations in half precision to bound memory (converted per batch)
        x_parts = [xb.half() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_dev, batch_size))
        learned = []
        pools_tr = []
        use_pool = multi_scale and (method == "fk" or base_pooled)

        def unfold(xb, stride):
            return xb.unfold(1, k, stride).flatten(start_dim=2)

        for l, h_dim in enumerate(hidden_dims):
            stride = 2 - ((l + 1) % 2)
            c_out = Y_tr_d.shape[1]
            if method == "rf":
                d_raw = unfold(x_parts[0].float(), stride).shape[-1]
                W = torch.randn((d_raw + 1, h_dim)).to(dev)
                W = W / W.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                x_parts = [act(concat_ones(unfold(xb.float(), stride)) @ W).half()
                           for xb in x_parts]
                learned.append({"mode": "rf", "stride": stride, "W": W})
                continue
            if method == "base":
                d_raw = unfold(x_parts[0].float(), stride).shape[-1]
                Q = torch.randn((d_raw + 1, h_dim)).to(dev)
                U = torch.randn((c_out, h_dim)).to(dev)
                gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float64, device=dev)
                xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float64, device=dev)
                n_tok = 0
                for xb, yb in zip(x_parts, y_parts):
                    xi_u = concat_ones(unfold(xb.float(), stride))          # (B, L, d+1) fp32
                    zt = (torch.sign(xi_u @ Q) + torch.sign(yb @ U)).reshape(-1, h_dim)
                    xf = xi_u.reshape(-1, d_raw + 1)
                    gram += xf.T @ xf
                    xtz += xf.T @ zt
                    n_tok += xf.shape[0]
                gram64 = gram.double() + reg_factor * torch.eye(d_raw + 1, dtype=torch.float64, device=dev)
                W = torch.linalg.solve(gram64, xtz.double()).float()
                x_parts = [act(concat_ones(unfold(xb.float(), stride)) @ W).half() for xb in x_parts]
                if use_pool and (l % 2 == 1):
                    pools_tr.append(torch.cat(
                        [layernorm_apply(torch.cat([xb.float().mean(dim=1), xb.float().amax(dim=1)], dim=-1))
                         for xb in x_parts], dim=0))
                learned.append({"mode": "base", "stride": stride, "W": W, "Q": Q, "U": U})
                continue
            # fk (v1/v2 via flags)
            d_raw = unfold(x_parts[0].float(), stride).shape[-1]
            cond = Conditioner(cond_mode)
            if cond_mode == "fs":
                chunks = (unfold(xb.float(), stride).reshape(-1, d_raw) for xb in x_parts)
                cond.fit_stream(chunks, d_raw)
            elif cond_mode == "zca":
                sum_x = torch.zeros(d_raw, device=dev)
                sum_xx = torch.zeros(d_raw, d_raw, device=dev)
                n_tok_z = 0
                for xb in x_parts:
                    xf = unfold(xb.float(), stride).reshape(-1, d_raw)
                    sum_x += xf.sum(dim=0)
                    sum_xx += xf.T @ xf
                    n_tok_z += xf.shape[0]
                mu_z = (sum_x / max(n_tok_z, 1)).unsqueeze(0)
                raw_cov = (sum_xx / max(n_tok_z, 1)) - (mu_z.T @ mu_z)
                cond.mu, cond.inv_p = fit_zca_from_cov(raw_cov, mu_z)
            Q = make_Q(d_raw, h_dim, orthogonal=orthogonal_qu, device=dev)
            U = make_U(c_out, h_dim, gain=0.8, orthogonal=orthogonal_qu, device=dev)
            gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float32, device=dev)
            xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float32, device=dev)
            zt_ss = 0.0
            n_tok = 0
            used_gain = label_gain
            for bi, (xb, yb) in enumerate(zip(x_parts, y_parts)):
                xi_u = unfold(xb.float(), stride)
                xb_d = cond(xi_u)
                xf = concat_ones(xb_d).reshape(-1, d_raw + 1)
                zt, batch_gain = synthesize_targets(
                    xb_d, yb, Q, U, g=g, label_gain=used_gain,
                    shift=shift_relu, return_gain=True,
                )
                if bi == 0:
                    used_gain = batch_gain
                zt = zt.reshape(-1, h_dim)
                gram += xf.T @ xf
                xtz += xf.T @ zt
                zt_ss += float((zt * zt).sum().item())
                n_tok += xf.shape[0]
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if auto_layers and n_tok > d_raw + 5:
                W = _gcv_solve(gram.double(), xtz.double(), n_tok, z_ss=z_ss_norm).float()
            elif n_tok > 0:
                W = safe_solve(gram + reg_factor * torch.eye(d_raw + 1, device=dev, dtype=gram.dtype), xtz)
            else:
                W = safe_solve(gram + reg_factor * torch.eye(d_raw + 1, device=dev, dtype=gram.dtype), xtz)
            x_parts = [act(concat_ones(cond(unfold(xb.float(), stride))) @ W).half()
                       for xb in x_parts]
            if multi_scale and (l % 2 == 1):
                pools_tr.append(torch.cat(
                    [layernorm_apply(torch.cat([xb.float().mean(dim=1), xb.float().amax(dim=1)], dim=-1))
                     for xb in x_parts], dim=0))
            learned.append({"mode": "fk", "stride": stride, "W": W, "cond": cond,
                            "Q": Q, "U": U, "gain": used_gain})

        # Head
        if method in ("base", "rf"):
            pool_tr = (torch.cat(pools_tr, dim=-1) if (use_pool and pools_tr)
                       else torch.cat([xb.float().mean(dim=1) for xb in x_parts], dim=0))
            A_out = concat_ones(pool_tr)
            G = A_out.T @ A_out + 1.0 * torch.eye(A_out.shape[1], device=dev, dtype=A_out.dtype)
            W_o = safe_solve(G, A_out.T @ (2.0 * Y_tr_d - 1.0))
        else:
            pool_tr = (torch.cat(pools_tr, dim=-1) if (multi_scale and pools_tr)
                       else torch.cat([xb.float().mean(dim=1) for xb in x_parts], dim=0))
            A_out, head_cond_fn = _fit_head_conditioner(pool_tr, cond_mode)
            solver = solve_adaptive(A_out, 2.0 * Y_tr_d - 1.0, lam=1.0, kernel=head_kernel,
                                    auto=head_auto)
        del x_parts, y_parts, pools_tr

        # Test forward
        pool_te = []
        readouts_te = [[] for _ in learned] if return_readouts else None
        for xb_h in torch.split(X_te.float(), batch_size):
            cur = xb_h.to(dev)
            scales = []
            for li, lp in enumerate(learned):
                xi = unfold(cur, lp["stride"])
                if lp["mode"] in ("base", "rf"):
                    z_pre = concat_ones(xi) @ lp["W"]
                    if return_readouts and lp["mode"] == "base":
                        ro = torch.tanh(z_pre - torch.sign(concat_ones(xi) @ lp["Q"])) @ torch.linalg.pinv(lp["U"])
                        readouts_te[li].append(ro.mean(dim=1).cpu())
                    cur = act(z_pre)
                    if use_pool and li % 2 == 1:
                        scales.append(layernorm_apply(
                            torch.cat([cur.mean(dim=1), cur.amax(dim=1)], dim=-1)))
                else:
                    xi_d = lp["cond"](xi)
                    z_pre = concat_ones(xi_d) @ lp["W"]
                    if return_readouts:
                        ro = exact_readout(z_pre, xi_d, lp["Q"], lp["U"],
                                           shift=shift_relu, label_gain=lp["gain"])
                        readouts_te[li].append(ro.mean(dim=1).cpu())
                    cur = act(z_pre)
                    if multi_scale and li % 2 == 1:
                        scales.append(layernorm_apply(
                            torch.cat([cur.mean(dim=1), cur.amax(dim=1)], dim=-1)))
            pool_te.append(torch.cat(scales, dim=-1)
                           if ((method == "fk" or use_pool) and scales) else cur.mean(dim=1))
        pool_te = torch.cat(pool_te, dim=0)
        if method in ("base", "rf"):
            logits_te = concat_ones(pool_te) @ W_o
        else:
            A_te_out = head_cond_fn(pool_te)
            logits_te = forward_adaptive(A_te_out, solver)
        if return_readouts:
            ro_out = [torch.cat(chunks, dim=0) if chunks else None for chunks in readouts_te]
            return logits_te.cpu(), ro_out
        return logits_te.cpu()


def _gcv_solve(G_norm, B_norm, n_rows, lam_default=10.0, z_ss=None):
    """Solve (G + lambda I) W = B with GCV-selected lambda (float64, small matrix).
    G_norm, B_norm, and z_ss = ||Z||_F^2 / n_rows are normalized by token count."""
    evals, evecs = torch.linalg.eigh(G_norm)
    evals = torch.clamp(evals, min=0.0)
    VtB = evecs.T @ B_norm
    zz_ss = float((B_norm * B_norm).sum().item()) if z_ss is None else float(z_ss)
    n = G_norm.shape[0]
    N = max(float(n_rows), n * 1.0)
    best_gcv, best_W = float("inf"), None
    for l_cand in (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0):
        W_c = evecs @ ((1.0 / (evals + l_cand)).unsqueeze(1) * VtB)
        rss = max(zz_ss - 2.0 * float((W_c * B_norm).sum().item())
                  + float((W_c * (G_norm @ W_c)).sum().item()), 1e-12)
        df = float((evals / (evals + l_cand)).sum().item())
        gcv = rss / (max(1.0 - df / N, 1e-3) ** 2)
        if gcv < best_gcv:
            best_gcv, best_W = gcv, W_c
    return best_W if best_W is not None else torch.linalg.solve(
        G_norm + lam_default * torch.eye(n, device=G_norm.device, dtype=torch.float64), B_norm)


# ---------------------------------------------------------------------------
# 2D-CNN family (CXR / OCT / CIFAR10)
# ---------------------------------------------------------------------------
def pad2d(x):
    x = torch.cat([x[:, :1, :, :], x, x[:, -1:, :, :]], dim=1)
    return torch.cat([x[:, :, :1, :], x, x[:, :, -1:, :]], dim=2)


def train_conv2d_fp(X_tr, Y_tr, X_te, Y_te, method="fk", hidden_dim=16, n_blocks=4,
                    kernel_size=3, activation="relu", reg_factor=10.0, cond_mode="ln",
                    g="tanh", label_gain=1.0, orthogonal_qu=False, auto_layers=True,
                    head_kernel="linear", head_auto=True, multi_scale=True,
                    base_pooled=False, ensemble_E=1, seed=0, batch_size=100, pad=False,
                    reduce_factor=1.0, shift_relu=0.0, return_members=False):
    _sync(X_tr)
    t0 = time.perf_counter()
    act = torch.relu
    logits_te_sum = None
    member_logits, member_times = [], []
    for e in range(ensemble_E):
        _sync(X_tr)
        te0 = time.perf_counter()
        eseed = seed * 100 + e
        set_seed(eseed)
        lh_te = _conv2d_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dim, n_blocks,
                               kernel_size, act, reg_factor, cond_mode, g, label_gain,
                               orthogonal_qu, auto_layers, head_kernel, head_auto,
                               multi_scale, base_pooled, eseed, batch_size, pad,
                               reduce_factor, shift_relu)
        _sync(X_tr)
        member_logits.append(lh_te)
        member_times.append(time.perf_counter() - te0)
        logits_te_sum = lh_te if logits_te_sum is None else logits_te_sum + lh_te
    dt = time.perf_counter() - t0
    if return_members:
        return logits_te_sum, dt, (member_logits, member_times)
    return logits_te_sum, dt


def _conv2d_single(X_tr, Y_tr, X_te, Y_te, method, hidden_dim, n_blocks, k, act,
                   reg_factor, cond_mode, g, label_gain, orthogonal_qu, auto_layers,
                   head_kernel, head_auto, multi_scale, base_pooled, seed, batch_size,
                   pad, reduce_factor, shift_relu):
    dev = X_tr.device
    with torch.no_grad():
        set_seed(seed)
        hidden_dims = [round(hidden_dim * 2 ** (i // 2)) for i in range(n_blocks * 2)]
        use_pool = multi_scale and (method == "fk" or base_pooled)

        def unfold(xb, stride):
            xi = pad2d(xb) if pad else xb
            return xi.unfold(1, k, stride).unfold(2, k, stride).flatten(start_dim=3)

        def pool2d(cur, is_last=False):
            parts = [cur.mean(dim=(1, 2)), cur.amax(dim=(1, 2))]
            if is_last and cur.shape[1] >= 2 and cur.shape[2] >= 2:
                hh, ww = cur.shape[1] // 2, cur.shape[2] // 2
                parts.extend([cur[:, :hh, :ww, :].mean(dim=(1, 2)),
                              cur[:, :hh, ww:, :].mean(dim=(1, 2)),
                              cur[:, hh:, :ww, :].mean(dim=(1, 2)),
                              cur[:, hh:, ww:, :].mean(dim=(1, 2))])
            return layernorm_apply(torch.cat(parts, dim=-1))

        Y_tr_d = Y_tr.to(dev)
        x_parts = [xb.half() for xb in torch.split(X_tr, batch_size)]
        y_parts = list(torch.split(Y_tr_d.unsqueeze(1).unsqueeze(1), batch_size))  # (B,1,1,C)
        learned = []
        pools_tr = []
        for l, h_dim in enumerate(hidden_dims):
            stride = 2 - ((l + 1) % 2)
            c_out = Y_tr_d.shape[1]
            d_raw = unfold(x_parts[0].float(), stride).shape[-1]
            if method == "rf":
                W = torch.randn((d_raw + 1, h_dim)).to(dev)
                W = W / W.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                x_parts = [act(concat_ones(unfold(xb.float(), stride)) @ W).half()
                           for xb in x_parts]
                learned.append({"mode": "rf", "stride": stride, "W": W})
                continue
            if method == "base":
                Q = torch.randn((d_raw + 1, h_dim)).to(dev)
                U = torch.randn((c_out, h_dim)).to(dev)
                gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float64, device=dev)
                xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float64, device=dev)
                n_tok = 0
                for xb, yb in zip(x_parts, y_parts):
                    xi_u = concat_ones(unfold(xb.float(), stride))
                    zt = (torch.sign(xi_u @ Q) + torch.sign(yb @ U)).reshape(-1, h_dim)
                    xf = xi_u.reshape(-1, d_raw + 1)
                    gram += (xf.T @ xf) * reduce_factor
                    xtz += (xf.T @ zt) * reduce_factor
                    n_tok += xf.shape[0]
                gram += reg_factor * torch.eye(d_raw + 1, dtype=torch.float64, device=dev)
                W = torch.linalg.solve(gram, xtz).float()
                x_parts = [act(concat_ones(unfold(xb.float(), stride)) @ W).half() for xb in x_parts]
                is_last = (l == len(hidden_dims) - 1)
                if use_pool and (l % 2 == 1):
                    pools_tr.append(torch.cat([pool2d(xb.float(), is_last=is_last) for xb in x_parts], dim=0))
                learned.append({"mode": "base", "stride": stride, "W": W})
                continue
            # fk
            cond = Conditioner(cond_mode)
            if cond_mode == "fs":
                chunks = (unfold(xb.float(), stride).reshape(-1, d_raw) for xb in x_parts)
                cond.fit_stream(chunks, d_raw)
            elif cond_mode == "zca":
                sum_x = torch.zeros(d_raw, device=dev)
                sum_xx = torch.zeros(d_raw, d_raw, device=dev)
                n_tok_z = 0
                for xb in x_parts:
                    xf = unfold(xb.float(), stride).reshape(-1, d_raw)
                    sum_x += xf.sum(dim=0)
                    sum_xx += xf.T @ xf
                    n_tok_z += xf.shape[0]
                mu_z = (sum_x / max(n_tok_z, 1)).unsqueeze(0)
                raw_cov = (sum_xx / max(n_tok_z, 1)) - (mu_z.T @ mu_z)
                cond.mu, cond.inv_p = fit_zca_from_cov(raw_cov, mu_z)
            Q = make_Q(d_raw, h_dim, orthogonal=orthogonal_qu, device=dev)
            U = make_U(c_out, h_dim, gain=0.8, orthogonal=orthogonal_qu, device=dev)
            gram = torch.zeros((d_raw + 1, d_raw + 1), dtype=torch.float32, device=dev)
            xtz = torch.zeros((d_raw + 1, h_dim), dtype=torch.float32, device=dev)
            zt_ss = 0.0
            n_tok = 0
            used_gain = label_gain
            for bi, (xb, yb) in enumerate(zip(x_parts, y_parts)):
                xi_u = unfold(xb.float(), stride)
                xb_d = cond(xi_u)
                xf = concat_ones(xb_d).reshape(-1, d_raw + 1)
                zt, batch_gain = synthesize_targets(
                    xb_d, yb, Q, U, g=g, label_gain=used_gain,
                    shift=shift_relu, return_gain=True,
                )
                if bi == 0:
                    used_gain = batch_gain
                zt = zt.reshape(-1, h_dim)
                gram += xf.T @ xf
                xtz += xf.T @ zt
                zt_ss += float((zt * zt).sum().item())
                n_tok += xf.shape[0]
            gram /= max(n_tok, 1)
            xtz /= max(n_tok, 1)
            z_ss_norm = zt_ss / max(n_tok, 1)
            if auto_layers and n_tok > d_raw + 5:
                W = _gcv_solve(gram.double(), xtz.double(), n_tok, z_ss=z_ss_norm).float()
            else:
                W = safe_solve(gram + reg_factor * torch.eye(d_raw + 1, device=dev, dtype=gram.dtype), xtz)
            x_parts = [act(concat_ones(cond(unfold(xb.float(), stride))) @ W).half()
                       for xb in x_parts]
            is_last = (l == len(hidden_dims) - 1)
            if multi_scale and (l % 2 == 1):
                pools_tr.append(torch.cat([pool2d(xb.float(), is_last=is_last) for xb in x_parts], dim=0))
            learned.append({"mode": "fk", "stride": stride, "W": W, "cond": cond})

        if method in ("base", "rf"):
            pool_tr = (torch.cat(pools_tr, dim=-1) if (use_pool and pools_tr)
                       else torch.cat([xb.float().mean(dim=(1, 2)) for xb in x_parts], dim=0))
            A_out = concat_ones(pool_tr)
            G = (A_out.T @ A_out) * reduce_factor + 1.0 * torch.eye(A_out.shape[1], device=dev, dtype=A_out.dtype)
            W_o = safe_solve(G, (A_out.T @ (2.0 * Y_tr_d - 1.0)) * reduce_factor)
        else:
            pool_tr = (torch.cat(pools_tr, dim=-1) if (multi_scale and pools_tr)
                       else torch.cat([xb.float().mean(dim=(1, 2)) for xb in x_parts], dim=0))
            A_out, head_cond_fn = _fit_head_conditioner(pool_tr, cond_mode)
            solver = solve_adaptive(A_out, 2.0 * Y_tr_d - 1.0, lam=1.0, kernel=head_kernel,
                                    auto=head_auto)
        del x_parts, y_parts, pools_tr

        pool_te = []
        for xb in torch.split(X_te.float(), 128):
            cur = xb.to(dev)
            scales = []
            for li, lp in enumerate(learned):
                xi = unfold(cur, lp["stride"])
                if lp["mode"] in ("base", "rf"):
                    cur = act(concat_ones(xi) @ lp["W"])
                    if use_pool and li % 2 == 1:
                        scales.append(pool2d(cur, is_last=(li == len(learned) - 1)))
                else:
                    cur = act(concat_ones(lp["cond"](xi)) @ lp["W"])
                    if multi_scale and li % 2 == 1:
                        scales.append(pool2d(cur, is_last=(li == len(learned) - 1)))
            pool_te.append(torch.cat(scales, dim=-1)
                           if ((method == "fk" or use_pool) and scales) else cur.mean(dim=(1, 2)))
        pool_te = torch.cat(pool_te, dim=0)
        if method in ("base", "rf"):
            logits_te = concat_ones(pool_te) @ W_o
        else:
            A_te_out = head_cond_fn(pool_te)
            logits_te = forward_adaptive(A_te_out, solver)
        return logits_te.cpu()


# ---------------------------------------------------------------------------
# ViT family (CIFAR2)
# ---------------------------------------------------------------------------
def extract_vit_patches(x, patch_size=4):
    N, H, W, C = x.shape
    p = patch_size
    x = x.reshape(N, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(N, (H // p) * (W // p), p * p * C)


def train_vit_fp(X_tr, Y_tr, X_te, Y_te, method="fk", patch_size=4, embed_dim=64,
                 num_heads=8, n_layers=4, mlp_dim=64, reg_factor=10.0, head_kernel="linear",
                 head_auto=True, cond_mode="ln", ensemble_E=1, seed=0, return_members=False):
    """ViT-style FP: patch embedding -> 4 attention blocks -> GAP -> adaptive head."""
    _sync(X_tr)
    t0 = time.perf_counter()
    logits_te_sum = None
    member_logits, member_times = [], []
    for e in range(ensemble_E):
        _sync(X_tr)
        te0 = time.perf_counter()
        eseed = seed * 100 + e
        lh_te = _vit_single(X_tr, Y_tr, X_te, Y_te, method, patch_size, embed_dim,
                            num_heads, n_layers, mlp_dim, reg_factor, head_kernel,
                            head_auto, cond_mode, eseed)
        _sync(X_tr)
        member_logits.append(lh_te)
        member_times.append(time.perf_counter() - te0)
        logits_te_sum = lh_te if logits_te_sum is None else logits_te_sum + lh_te
    dt = time.perf_counter() - t0
    if return_members:
        return logits_te_sum, dt, (member_logits, member_times)
    return logits_te_sum, dt


def _vit_single(X_tr, Y_tr, X_te, Y_te, method, patch_size, embed_dim, num_heads,
                n_layers, mlp_dim, reg_factor, head_kernel, head_auto, cond_mode, seed):
    dev = X_tr.device
    with torch.no_grad():
        set_seed(seed)
        head_dim = embed_dim // num_heads
        P_tr = extract_vit_patches(X_tr, patch_size)
        P_te = extract_vit_patches(X_te, patch_size)
        N, R, d_p = P_tr.shape
        n_ph = int(R ** 0.5)
        coords_1d = torch.linspace(-1.0, 1.0, n_ph, device=dev)
        gy, gx = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
        pos_2d = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).unsqueeze(0)
        P_tr = torch.cat([P_tr, pos_2d.expand(N, -1, -1)], dim=-1)
        P_te = torch.cat([P_te, pos_2d.expand(P_te.shape[0], -1, -1)], dim=-1)
        d_p = P_tr.shape[-1]
        Y = Y_tr.to(dev)
        C = Y.shape[1]

        if method == "base":
            Q_emb = torch.randn((d_p, embed_dim)).to(dev)
            U_emb = torch.randn((C, embed_dim)).to(dev)
            Zt_emb = torch.sign(P_tr @ Q_emb) + torch.sign(Y[:, None, :] @ U_emb)
            X_f = concat_ones(P_tr).reshape(-1, d_p + 1)
            W_emb = safe_solve(X_f.T @ X_f + reg_factor * torch.eye(d_p + 1, device=dev, dtype=X_f.dtype),
                               X_f.T @ Zt_emb.reshape(-1, embed_dim))
            H_tr = torch.relu(concat_ones(P_tr) @ W_emb)
            H_te = torch.relu(concat_ones(P_te) @ W_emb)
        elif method == "rf":
            W_emb = torch.randn((d_p + 1, embed_dim)).to(dev)
            W_emb = W_emb / W_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            H_tr = torch.relu(concat_ones(P_tr) @ W_emb)
            H_te = torch.relu(concat_ones(P_te) @ W_emb)
        else:
            if cond_mode == "zca":
                P_f = P_tr.reshape(-1, d_p)
                mu, inv = fit_zca(P_f)
                P_hat = apply_zca(P_f, mu, inv).reshape(N, R, d_p)
                P_te_hat = apply_zca(P_te.reshape(-1, d_p), mu, inv).reshape(-1, R, d_p)
            elif cond_mode == "fs":
                cf = Conditioner("fs")
                cf.fit(P_tr.reshape(-1, d_p))
                P_hat = cf(P_tr.reshape(-1, d_p)).reshape(N, R, d_p)
                P_te_hat = cf(P_te.reshape(-1, d_p)).reshape(-1, R, d_p)
            else:
                P_hat = layernorm_apply(P_tr)
                P_te_hat = layernorm_apply(P_te)
            Q_emb = make_Q(d_p, embed_dim, orthogonal=True, device=dev)
            U_emb = make_U(C, embed_dim, gain=0.8, orthogonal=True, device=dev)
            Zt_emb = synthesize_targets(P_hat, Y[:, None, :].expand(N, R, C), Q_emb, U_emb,
                                        g="tanh", label_gain=1.0)
            X_f = concat_ones(P_hat).reshape(-1, d_p + 1)
            W_emb = safe_solve(X_f.T @ X_f + reg_factor * torch.eye(d_p + 1, device=dev, dtype=X_f.dtype),
                               X_f.T @ Zt_emb.reshape(-1, embed_dim))
            H_tr = torch.relu(concat_ones(P_hat) @ W_emb)
            H_te = torch.relu(concat_ones(P_te_hat) @ W_emb)

        for _ in range(n_layers):
            if method == "base":
                H_in, H_te_in = H_tr, H_te
            else:
                H_in, H_te_in = layernorm_apply(H_tr), layernorm_apply(H_te)
            d_h = H_in.shape[-1]
            heads_tr, heads_te = [], []
            for _h in range(num_heads):
                if method == "base":
                    U_shared = torch.randn((C, head_dim)).to(dev)
                    Hf = H_in.reshape(-1, d_h)
                    Gf = Hf.T @ Hf + reg_factor * torch.eye(d_h, device=dev, dtype=Hf.dtype)

                    def fit_base(u_mat):
                        Qp = torch.randn((d_h, head_dim)).to(dev)
                        Zt = torch.sign(H_in @ Qp) + torch.sign(Y[:, None, :] @ u_mat)
                        return safe_solve(Gf, Hf.T @ Zt.reshape(-1, head_dim))

                    Wq, Wk, Wv = fit_base(U_shared), fit_base(U_shared), fit_base(U_shared)
                    q_tr, k_tr, v_tr = H_in @ Wq, H_in @ Wk, H_in @ Wv
                    q_te, k_te, v_te = H_te_in @ Wq, H_te_in @ Wk, H_te_in @ Wv
                elif method == "rf":
                    Wq = torch.randn((d_h, head_dim)).to(dev) / math.sqrt(d_h)
                    Wk = torch.randn((d_h, head_dim)).to(dev) / math.sqrt(d_h)
                    Wv = torch.randn((d_h, head_dim)).to(dev) / math.sqrt(d_h)
                    q_tr, k_tr, v_tr = H_in @ Wq, H_in @ Wk, H_in @ Wv
                    q_te, k_te, v_te = H_te_in @ Wq, H_te_in @ Wk, H_te_in @ Wv
                else:
                    U_qk = make_U(C, head_dim, gain=0.8, orthogonal=True, device=dev)
                    U_v = make_U(C, head_dim, gain=0.8, orthogonal=True, device=dev)
                    H_aug3 = concat_ones(H_in)                      # (N, R, d_h+1)
                    H_aug = H_aug3.reshape(-1, d_h + 1)             # (N*R, d_h+1)
                    Gf = H_aug.T @ H_aug + reg_factor * torch.eye(d_h + 1, device=dev, dtype=H_aug.dtype)

                    def fit_fk(u_mat):
                        Qp = make_Q(d_h, head_dim, orthogonal=True, device=dev)
                        Zt = synthesize_targets(H_in, Y[:, None, :].expand(N, R, C), Qp,
                                                u_mat, g="tanh", label_gain=1.0)
                        return safe_solve(Gf, H_aug.T @ Zt.reshape(-1, head_dim))

                    Wq, Wk, Wv = fit_fk(U_qk), fit_fk(U_qk), fit_fk(U_v)
                    H_te_aug = concat_ones(H_te_in)                 # (Nte, R, d_h+1)
                    q_tr, k_tr, v_tr = H_aug3 @ Wq, H_aug3 @ Wk, H_aug3 @ Wv
                    q_te, k_te, v_te = H_te_aug @ Wq, H_te_aug @ Wk, H_te_aug @ Wv
                att_tr = torch.softmax((q_tr @ k_tr.transpose(1, 2)) / math.sqrt(head_dim), dim=-1) @ v_tr
                att_te = torch.softmax((q_te @ k_te.transpose(1, 2)) / math.sqrt(head_dim), dim=-1) @ v_te
                heads_tr.append(att_tr)
                heads_te.append(att_te)
            attn_tr = torch.cat(heads_tr, dim=-1) + (H_tr if method != "base" else 0.0)
            attn_te = torch.cat(heads_te, dim=-1) + (H_te if method != "base" else 0.0)
            if method == "base":
                M_aug, M_te_aug = concat_ones(attn_tr), concat_ones(attn_te)
                Qm = torch.randn((embed_dim + 1, mlp_dim)).to(dev)
                Um = torch.randn((C, mlp_dim)).to(dev)
                Ztm = torch.sign(M_aug @ Qm) + torch.sign(Y[:, None, :] @ Um)
                Mf = M_aug.reshape(-1, embed_dim + 1)
                Wm = safe_solve(Mf.T @ Mf + reg_factor * torch.eye(embed_dim + 1, device=dev, dtype=Mf.dtype),
                                Mf.T @ Ztm.reshape(-1, mlp_dim))
                H_tr, H_te = torch.relu(M_aug @ Wm), torch.relu(M_te_aug @ Wm)
            elif method == "rf":
                M_aug, M_te_aug = concat_ones(attn_tr), concat_ones(attn_te)
                Wm = torch.randn((embed_dim + 1, mlp_dim)).to(dev)
                Wm = Wm / Wm.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                H_tr, H_te = torch.relu(M_aug @ Wm), torch.relu(M_te_aug @ Wm)
            else:
                M_in, M_te_in = layernorm_apply(attn_tr), layernorm_apply(attn_te)
                Qm = make_Q(embed_dim, mlp_dim, orthogonal=True, device=dev)
                Um = make_U(C, mlp_dim, gain=0.8, orthogonal=True, device=dev)
                Ztm = synthesize_targets(M_in, Y[:, None, :].expand(N, R, C), Qm, Um,
                                         g="tanh", label_gain=1.0)
                Mf = concat_ones(M_in).reshape(-1, embed_dim + 1)
                Wm = safe_solve(Mf.T @ Mf + reg_factor * torch.eye(embed_dim + 1, device=dev, dtype=Mf.dtype),
                                Mf.T @ Ztm.reshape(-1, mlp_dim))
                H_tr = torch.relu(concat_ones(M_in) @ Wm) + attn_tr
                H_te = torch.relu(concat_ones(M_te_in) @ Wm) + attn_te

        A_tr, A_te = H_tr.mean(dim=1), H_te.mean(dim=1)
        if method == "base":
            A_tr_h, A_te_h = concat_ones(A_tr), concat_ones(A_te)
            W_o = safe_solve(A_tr_h.T @ A_tr_h + reg_factor * torch.eye(A_tr_h.shape[1], device=dev, dtype=A_tr_h.dtype),
                             A_tr_h.T @ (2.0 * Y - 1.0))
            logits_te = A_te_h @ W_o
        elif method == "rf":
            A_tr_h, A_te_h = concat_ones(A_tr), concat_ones(A_te)
            W_o = safe_solve(A_tr_h.T @ A_tr_h + 1.0 * torch.eye(A_tr_h.shape[1], device=dev, dtype=A_tr_h.dtype),
                             A_tr_h.T @ (2.0 * Y - 1.0))
            logits_te = A_te_h @ W_o
        else:
            if cond_mode == "zca":
                mu_o, inv_o = fit_zca(A_tr)
                A_tr_h, A_te_h = apply_zca(A_tr, mu_o, inv_o), apply_zca(A_te, mu_o, inv_o)
            elif cond_mode == "fs":
                cf = Conditioner("fs")
                cf.fit(A_tr)
                A_tr_h, A_te_h = cf(A_tr), cf(A_te)
            else:
                A_tr_h, A_te_h = layernorm_apply(A_tr), layernorm_apply(A_te)
            solver = solve_adaptive(A_tr_h, 2.0 * Y - 1.0, lam=1.0, kernel=head_kernel,
                                    auto=head_auto)
            logits_te = forward_adaptive(A_te_h, solver)
        return logits_te.cpu()
