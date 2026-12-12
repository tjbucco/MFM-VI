"""Dataset loaders, synthetic data generators, and prior config builders."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler

from dynmfm_vi.families.categorical import encode_categorical_onehot
from dynmfm_vi.samplers.r_bridge import find_rscript
from dynmfm_vi.samplers.ts_python import sample_dirichlet_robust
from .paths import DATA_DIR

FEAR_CAT_SIZES = (3, 3, 4)  # F (3), C (3), M (4)
FEAR_COL_NAMES = ["F", "C", "M"]
FEAR_CAT_LABELS = ["F1", "F2", "F3", "C1", "C2", "C3", "M1", "M2", "M3", "M4"]

# Exact 36-cell contingency counts for N=93 children (Stern et al., 1994; telescope::Bayesian_LCA)
FEAR_FREQ = np.array(
    [
        5, 15, 3, 2, 4, 4, 3, 1, 1, 2, 4, 2,
        0, 2, 0, 0, 1, 3, 2, 1, 2, 1, 3, 3,
        2, 4, 1, 0, 0, 4, 1, 3, 2, 2, 7, 3,
    ],
    dtype=int,
)

# Stern et al. (1994) 2-class reference probabilities (row 0 = low reactivity, row 1 = high reactivity)
PI_STERN = np.array(
    [
        [0.74, 0.26, 0.00, 0.71, 0.08, 0.21, 0.22, 0.60, 0.12, 0.06],
        [0.00, 0.32, 0.68, 0.28, 0.31, 0.41, 0.14, 0.19, 0.40, 0.27],
    ],
    dtype=float,
)


def generate_simulated_4(
    N: int = 400, seed: int = 2024
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """4-component anisotropic overlapping 2D Gaussian mixture."""
    rng = np.random.default_rng(seed)
    true_mu = np.array(
        [
            [-1.1875, 0.0625],
            [0.6875, 0.4375],
            [-0.2500, 3.3750],
            [1.2500, 2.6250],
        ],
        dtype=float,
    )
    true_cov = np.array(
        [
            [[1.0, 0.3], [0.3, 0.5]],
            [[0.5, -0.1], [-0.1, 0.7]],
            [[0.7, 0.0], [0.0, 0.3]],
            [[0.25, 0.05], [0.05, 0.30]],
        ],
        dtype=float,
    )
    eta = np.full(4, 0.25, dtype=float)
    labels = rng.choice(4, size=N, p=eta)
    Y = np.zeros((N, 2), dtype=float)
    for k in range(4):
        idx = labels == k
        if np.any(idx):
            Y[idx] = rng.multivariate_normal(true_mu[k], true_cov[k], size=int(idx.sum()))
    return Y, labels, eta, true_mu, true_cov


def generate_sim4_grid(
    N: int = 400,
    p: int = 2,
    seed: int = 12345,
    sep_scale: float = 1.0,
    eta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """First 4 components of simulated_8: (2,0), (2,5), (6,0), (6,5) with covariance I_p."""
    if p < 2 or p % 2 != 0:
        raise ValueError("sim4_grid requires even p >= 2.")
    rng = np.random.default_rng(seed)
    base_mus = np.array(
        [[2.0, 0.0], [2.0, 5.0], [6.0, 0.0], [6.0, 5.0]],
        dtype=float,
    )
    if sep_scale != 1.0:
        center = base_mus.mean(axis=0, keepdims=True)
        base_mus = center + float(sep_scale) * (base_mus - center)

    n_rep = p // 2
    mus = np.tile(base_mus, (1, n_rep)) / np.sqrt(n_rep) if n_rep > 1 else base_mus

    if eta is None:
        eta_vec = np.full(4, 0.25, dtype=float)
    else:
        eta_vec = np.asarray(eta, dtype=float).copy()
        if eta_vec.shape != (4,) or np.any(eta_vec < 0.0) or eta_vec.sum() <= 0.0:
            raise ValueError("eta must be a non-negative length-4 weight vector with positive sum.")
        eta_vec /= eta_vec.sum()

    sigmas = np.broadcast_to(np.eye(p), (4, p, p)).copy()
    z = rng.choice(4, size=N, replace=True, p=eta_vec)
    Y = mus[z] + rng.standard_normal((N, p))
    return Y, z, eta_vec, mus, sigmas


def generate_sim4_data(
    dataset: str,
    N: int,
    p: int,
    seed: int,
    sep_scale: float = 1.0,
    eta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "sim4_grid":
        return generate_sim4_grid(N=N, p=p, seed=seed, sep_scale=sep_scale, eta=eta)
    if dataset == "simulated_4":
        if p != 2:
            raise ValueError("dataset='simulated_4' is only defined for p=2.")
        Y, z, eta_def, mu, cov = generate_simulated_4(N=N, seed=seed)
        if eta is None:
            return Y, z, eta_def, mu, cov
        eta_vec = np.asarray(eta, dtype=float).copy()
        eta_vec /= eta_vec.sum()
        rng = np.random.default_rng(seed)
        z = rng.choice(4, size=N, replace=True, p=eta_vec)
        Y = np.zeros((N, 2), dtype=float)
        for k in range(4):
            idx = z == k
            if np.any(idx):
                Y[idx] = rng.multivariate_normal(mu[k], cov[k], size=int(idx.sum()))
        return Y, z, eta_vec, mu, cov
    raise ValueError(f"Unknown dataset: {dataset!r}")


def generate_hetero8(
    N: int = 500,
    p: int = 4,
    spacing: float = 5.5,
    seed: int = 12345,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K=8 Gaussian mixture with alternating compact and elongated elliptical clusters."""
    if p < 2:
        raise ValueError("hetero8 requires p >= 2.")
    rng = np.random.default_rng(seed)
    s = float(spacing)
    mus_2d = np.array(
        [
            [0.0, 0.0], [0.0, s], [s, 0.0], [s, s],
            [2.0 * s, 0.0], [2.0 * s, s], [3.0 * s, 0.0], [3.0 * s, s],
        ],
        dtype=float,
    )
    covs_2d = np.array(
        [
            [[0.35, 0.0], [0.0, 0.35]],
            [[2.2, 1.1], [1.1, 1.4]],
            [[2.0, -1.0], [-1.0, 1.3]],
            [[0.4, 0.0], [0.0, 0.4]],
            [[0.35, 0.1], [0.1, 0.45]],
            [[2.3, 0.9], [0.9, 1.2]],
            [[1.9, -0.9], [-0.9, 1.4]],
            [[0.4, 0.0], [0.0, 0.4]],
        ],
        dtype=float,
    )
    K = 8
    eta = np.full(K, 1.0 / K, dtype=float)
    true_mu = np.zeros((K, p), dtype=float)
    true_mu[:, :2] = mus_2d
    true_cov = np.broadcast_to(np.eye(p), (K, p, p)).copy()
    true_cov[:, :2, :2] = covs_2d

    z = rng.choice(K, size=N, p=eta)
    Y = np.empty((N, p), dtype=float)
    for k in range(K):
        m = z == k
        nk = int(m.sum())
        if nk == 0:
            continue
        L2 = np.linalg.cholesky(covs_2d[k])
        Y[m, :2] = mus_2d[k] + rng.standard_normal((nk, 2)) @ L2.T
        if p > 2:
            Y[m, 2:] = rng.standard_normal((nk, p - 2))
    return Y, z, eta, true_mu, true_cov


def build_shared_model_config(Y: np.ndarray, dataset_name: str, T: int) -> Dict[str, Any]:
    """Shared dynamic MFM hyperparameters matching CAVI and Telescoping Sampler."""
    p = Y.shape[1]
    nu0 = float(p + 4)
    m0 = Y.mean(axis=0)
    emp_cov = np.atleast_2d(np.cov(Y, rowvar=False))
    if dataset_name in ("simulated_8", "scalable_4"):
        B0 = (nu0 + p + 1.0) * np.eye(p)
    else:
        B0 = emp_cov * (nu0 - p - 1.0)
    B0 = 0.5 * (B0 + B0.T)
    return dict(
        T=int(T),
        a0=1.0,
        b0=0.30,
        a_l=1.0,
        a_pi=4.0,
        b_pi=3.0,
        beta0=0.05,
        nu0=nu0,
        m0=m0,
        B0=B0,
    )


def build_experiment_config(
    Y: np.ndarray,
    dataset: str,
    T: int,
    prior_mode: str = "default",
    a0: Optional[float] = None,
    b0: Optional[float] = None,
    beta0: Optional[float] = None,
) -> Dict[str, Any]:
    if prior_mode == "default":
        cfg_name = "simulated_8" if dataset == "sim4_grid" else "simulated_4"
        cfg = build_shared_model_config(Y, cfg_name, T=T)
    elif prior_mode == "uninformative":
        p = Y.shape[1]
        cfg = dict(
            T=int(T),
            a0=1.0,
            b0=0.30,
            a_l=1.0,
            a_pi=4.0,
            b_pi=3.0,
            beta0=0.05,
            nu0=float(p + 2),
            m0=Y.mean(axis=0),
            B0=5.5 * np.eye(p),
        )
    else:
        raise ValueError(f"Unknown prior_mode: {prior_mode!r}")

    cfg["adf1"] = 6.0
    cfg["adf2"] = 3.0
    if a0 is not None:
        cfg["a0"] = float(a0)
    if b0 is not None:
        cfg["b0"] = float(b0)
    if beta0 is not None:
        cfg["beta0"] = float(beta0)
    return cfg


def build_indep_G0(Y: np.ndarray, sF: Optional[float]):
    if sF is None:
        return None
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-8)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return (float(sF) * g0 / c0) * np.diag(1.0 / (R0 ** 2))


def sample_mfm_prior_weights(
    K: int = 4, a0: float = 1.0, b0: float = 0.30, seed: int = 77777
) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    alpha_eta = float(rng.gamma(shape=a0, scale=1.0 / b0))
    eta, _ = sample_dirichlet_robust(np.full(K, alpha_eta / float(K)), rng)
    return eta, alpha_eta


def load_thyroid_data(
    rscript_exe: Optional[Path] = None, data_dir: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load thyroid.csv from `data_dir` (default `DATA_DIR/thyroid`) or export `mclust::thyroid` via Rscript."""
    cache_dir = Path(data_dir) if data_dir is not None else (DATA_DIR / "thyroid")
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "thyroid.csv"
    if not csv_path.exists():
        default_csv = DATA_DIR / "thyroid" / "thyroid.csv"
        if default_csv.exists():
            csv_path = default_csv
        else:
            exe = rscript_exe if rscript_exe is not None else find_rscript(None)
            r_expr = (
                f"data('thyroid', package='mclust'); "
                f"write.csv(thyroid, file='{csv_path.as_posix()}', row.names=FALSE)"
            )
            proc = subprocess.run([str(exe), "-e", r_expr], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to export mclust::thyroid from R:\n{proc.stderr}")

    df = pd.read_csv(csv_path)
    diag_col = df.columns[0]
    feat_cols = list(df.columns[1:6])
    Y = df[feat_cols].to_numpy(dtype=float)
    cats = pd.Categorical(df[diag_col])
    z_true = cats.codes.astype(int)
    class_names = [str(c) for c in cats.categories]
    return Y, z_true, class_names, feat_cols


def build_thyroid_cavi_config(Y: np.ndarray, T: int, args: argparse.Namespace) -> Dict[str, Any]:
    cfg = build_shared_model_config(Y, "thyroid", T=T)
    p = Y.shape[1]
    if args.thyroid_prior == "sfs_matched":
        R0 = np.ptp(Y, axis=0)
        c0 = 2.5 + (p - 1.0) / 2.0
        cfg["nu0"] = float(2.0 * c0)
        cfg["beta0"] = 0.01
        cfg["m0"] = np.median(Y, axis=0)
        cfg["B0"] = 2.0 * (c0 / 100.0) * np.diag(R0 ** 2)
    elif args.thyroid_prior == "diag_var":
        cfg["nu0"] = float(p + 2)
        cfg["beta0"] = 0.01
        cfg["m0"] = np.median(Y, axis=0)
        cfg["B0"] = np.diag(np.var(Y, axis=0))
    if args.nu0 is not None:
        cfg["nu0"] = float(args.nu0)
    if args.B0_scale is not None:
        if args.thyroid_prior == "empirical":
            emp_cov = np.atleast_2d(np.cov(Y, rowvar=False))
            cfg["B0"] = float(args.B0_scale) * 0.5 * (emp_cov + emp_cov.T)
        else:
            cfg["B0"] = float(args.B0_scale) * cfg["B0"]
    if args.a0 is not None:
        cfg["a0"] = float(args.a0)
    if args.b0 is not None:
        cfg["b0"] = float(args.b0)
    if args.beta0 is not None:
        cfg["beta0"] = float(args.beta0)
    return cfg


def load_fear_data(data_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Construct the exact Stern et al. (1994) Fear dataset (N=93, columns F, C, M)."""
    cache_dir = Path(data_dir) if data_dir is not None else (DATA_DIR / "fear")
    cache_dir.mkdir(parents=True, exist_ok=True)
    F_pat = np.tile(np.repeat(np.arange(1, 4), 4), 3)
    C_pat = np.repeat(np.arange(1, 4), 12)
    M_pat = np.tile(np.arange(1, 5), 9)
    pattern = np.column_stack([F_pat, C_pat, M_pat])
    Y_int = np.repeat(pattern, FEAR_FREQ, axis=0)
    assert Y_int.shape == (93, 3), f"Expected (93, 3), got {Y_int.shape}"

    csv_path = cache_dir / "fear.csv"
    if not csv_path.exists():
        pd.DataFrame(Y_int, columns=FEAR_COL_NAMES).to_csv(csv_path, index=False)

    Y_onehot, cat_sizes = encode_categorical_onehot(Y_int, cat_sizes=FEAR_CAT_SIZES)
    assert cat_sizes == FEAR_CAT_SIZES
    return Y_int, Y_onehot


_SOIL_DATA_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def load_soil_split(mode: str = "std") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Statlog Landsat SOIL central-pixel 4 bands (cols 16:20):
    fit on sat.tst (N=2000), disjoint held-out on sat.trn (N=4435)."""
    if mode in _SOIL_DATA_CACHE:
        return _SOIL_DATA_CACHE[mode]
    stat_dir = DATA_DIR / "statlog"
    tst = np.loadtxt(stat_dir / "sat.tst")
    trn = np.loadtxt(stat_dir / "sat.trn")
    X_fit, y_fit = tst[:, 16:20], tst[:, 36].astype(int)
    X_held, y_held = trn[:, 16:20], trn[:, 36].astype(int)
    if mode == "std":
        tf = StandardScaler().fit(X_fit)
    elif mode == "yj":
        tf = PowerTransformer(method="yeo-johnson", standardize=True).fit(X_fit)
    else:
        raise ValueError(f"Unknown soil transform mode: {mode!r}")
    Y_fit = np.ascontiguousarray(tf.transform(X_fit), dtype=np.float64)
    Y_held = np.ascontiguousarray(tf.transform(X_held), dtype=np.float64)
    _SOIL_DATA_CACHE[mode] = (Y_fit, y_fit, Y_held, y_held)
    return Y_fit, y_fit, Y_held, y_held


def load_pendigits(path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return X (n, 16) float, y (n,) int in 0..9."""
    def read_txt(f):
        A = np.loadtxt(f, delimiter=",")
        return A[:, :-1].astype(float), A[:, -1].astype(int)

    if path is None:
        path = str(DATA_DIR / "pendigits")

    if os.path.isdir(path):
        parts = [
            read_txt(os.path.join(path, f))
            for f in ("pendigits.tra", "pendigits.tes")
            if os.path.exists(os.path.join(path, f))
        ]
        if parts:
            return np.vstack([q[0] for q in parts]), np.concatenate([q[1] for q in parts])

    if os.path.isfile(path):
        return read_txt(path)

    import ssl
    import urllib.request

    cache = path if not path.endswith((".txt", ".csv")) else str(DATA_DIR / "pendigits")
    os.makedirs(cache, exist_ok=True)
    base = "https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/"
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    parts = []
    for f in ("pendigits.tra", "pendigits.tes"):
        dst = os.path.join(cache, f)
        if not os.path.exists(dst):
            print(f"downloading {base + f} -> {dst}", flush=True)
            with urllib.request.urlopen(base + f, context=ctx, timeout=60) as r, open(dst, "wb") as g:
                g.write(r.read())
        parts.append(read_txt(dst))
    return np.vstack([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
