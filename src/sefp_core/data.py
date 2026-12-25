"""Dataset loading utilities (Mendeley fp_datasets, accession fb7xddyxs4; MedMNIST; UCR ECG5000)."""
import glob
import os
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("SEFP_DATA_DIR", os.path.join(ROOT_DIR, "data"))


def load_dataset(name: str):
    """Load a pre-processed dataset archive (`<name>_data.npz`) from DATA_DIR."""
    matches = glob.glob(os.path.join(DATA_DIR, "**", f"{name}_data.npz"), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"'{name}_data.npz' not found in '{DATA_DIR}'.\n"
            "  - For MedMNIST / ECG5000 datasets, run: python experiments/prepare_data.py\n"
            "  - For base-paper datasets (FashionMNIST, Promoters, PTBXL-MI, CIFAR10, CXR, OCT), "
            "download Mendeley accession 'fb7xddyxs4' into ./data/ or set SEFP_DATA_DIR.\n"
            "  - For an instant zero-download run, execute: python examples/quickstart_demo.py"
        )
    npz = np.load(matches[0], allow_pickle=True)
    arrs = []
    for k in ["X_trainval", "Y_trainval", "X_test", "Y_test", "folds"]:
        arr = npz[k]
        if arr.dtype == object:
            arr = arr.item() if arr.ndim == 0 else np.array(list(arr))
        arrs.append(torch.tensor(np.asarray(arr)))
    X_tv, Y_tv, X_te, Y_te, folds = arrs
    return X_tv.float(), Y_tv.float(), X_te.float(), Y_te.float(), folds


def subsample_dataset(x, y, n_per_class: int, seed: int | None = None):
    """Draw up to `n_per_class` samples per class without replacement."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    idxs = []
    for c in range(y.shape[1]):
        idx_c = torch.where(y[:, c] == 1)[0]
        perm = torch.randperm(len(idx_c), generator=g)
        idxs.append(idx_c[perm[:n_per_class]])
    idx = torch.cat(idxs)
    return x[idx], y[idx]
