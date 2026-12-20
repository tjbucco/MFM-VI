"""Zero-leakage DBPedia-14 vMF geometry & clustering diagnostic (centering, ABTT, PCA, whitened PCA, kappa sweep)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import gc
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from dynmfm_vi.baselines import DPMixtureSVI_vMF, FiniteMixtureSVI_vMF
from dynmfm_vi.families.vmf import _inv_A_p
from dynmfm_vi.tied_mfm import TiedMFM_vMF
from experiments.common.paths import DATA_DIR, OUTPUTS_DIR
from experiments.svi.run_benchmarks import _chunked_assign, _eval_kplus, _stratified_subset

METHODS = ("MFM", "DP", "SFM01", "SFM1")
CHUNK_ROWS = 20000
_MODE_RE = re.compile(r"^(raw|center|abtt([1-9]\d*)|pca([1-9]\d*)|pcaw([1-9]\d*))$")
_ELBO_TRACE_ATTRS = (
    "elbo_history_",
    "elbo_history",
    "elbos_",
    "elbos",
    "elbo_trace_",
    "elbo_trace",
)
_ELBO_SCALAR_ATTRS = (
    "best_elbo_",
    "best_elbo",
    "final_elbo_",
    "final_elbo",
    "elbo_",
    "elbo",
    "lower_bound_",
    "lower_bound",
)
_ELBO_METHODS = (
    "elbo",
    "compute_elbo",
    "estimate_elbo",
    "score_elbo",
    "_elbo",
)
_RESP_METHODS = (
    "predict_proba",
    "responsibilities",
    "posterior_responsibilities",
    "_responsibilities",
)


def _to_finite_float(val) -> float | None:
    if val is None or isinstance(val, (bool, str, bytes)):
        return None
    try:
        arr = np.asarray(val)
        if arr.ndim != 0:
            return None
        f = float(arr)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _parse_mode(mode: str) -> tuple[str, int]:
    """Return (kind, k) where kind in {'raw', 'center', 'abtt', 'pca', 'pcaw'}."""
    m = _MODE_RE.match(mode)
    if m is None:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected 'raw', 'center', "
            f"'abtt<m>', 'pca<d>', or 'pcaw<d>' (e.g., pca32, pcaw64)."
        )
    if mode in ("raw", "center"):
        return mode, 0
    if m.group(2) is not None:
        return "abtt", int(m.group(2))
    if m.group(3) is not None:
        return "pca", int(m.group(3))
    return "pcaw", int(m.group(4))


def _raw_paths() -> tuple[Path, Path, Path]:
    base = DATA_DIR / "dbpedia14"
    return (
        base / "bge_base_train_cls_f16.npy",
        base / "bge_base_test_cls_f16.npy",
        base / "y_test.npy",
    )


def _preprocessed_paths(mode: str) -> tuple[Path, Path]:
    if mode == "raw":
        tr_raw, te_raw, _ = _raw_paths()
        return tr_raw, te_raw
    prep_dir = DATA_DIR / "dbpedia14" / "preprocessed"
    return (
        prep_dir / f"bge_train_{mode}_f16.npy",
        prep_dir / f"bge_test_{mode}_f16.npy",
    )


def _fit_train_center_and_pcs(
    tr_path: Path, max_k: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Compute exact training mean, top-k eigenvalues/eigenvectors, and total variance strictly on train split."""
    X_tr = np.load(tr_path, mmap_mode="r")
    n_tr, dim = X_tr.shape
    if max_k > dim:
        raise ValueError(f"Requested {max_k} PCs, but input dimension is {dim}.")

    sum_vec = np.zeros(dim, dtype=np.float64)
    for lo in range(0, n_tr, CHUNK_ROWS):
        hi = min(n_tr, lo + CHUNK_ROWS)
        sum_vec += np.asarray(X_tr[lo:hi], dtype=np.float64).sum(axis=0)
    mu_tr = sum_vec / float(n_tr)

    if max_k <= 0:
        return mu_tr, None, None, 0.0

    cov_tr = np.zeros((dim, dim), dtype=np.float64)
    for lo in range(0, n_tr, CHUNK_ROWS):
        hi = min(n_tr, lo + CHUNK_ROWS)
        xc = np.asarray(X_tr[lo:hi], dtype=np.float64) - mu_tr[None, :]
        cov_tr += xc.T @ xc
    cov_tr /= float(n_tr)

    eigvals, eigvecs = np.linalg.eigh(cov_tr)
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(eigvals.sum())
    eigvals_top = np.ascontiguousarray(eigvals[-max_k:][::-1])
    U_top = np.ascontiguousarray(eigvecs[:, -max_k:][:, ::-1])
    return mu_tr, eigvals_top, U_top, total_var


def _transform_and_cache(
    src_path: Path,
    dst_path: Path,
    mu_tr: np.ndarray,
    kind: str,
    U_k: np.ndarray | None = None,
    inv_sqrt_eigvals: np.ndarray | None = None,
):
    src = np.load(src_path, mmap_mode="r")
    n, dim = src.shape
    out_dim = U_k.shape[1] if kind in ("pca", "pcaw") else dim
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".tmp.npy")
    dst = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n, out_dim))

    for lo in range(0, n, CHUNK_ROWS):
        hi = min(n, lo + CHUNK_ROWS)
        xc = np.asarray(src[lo:hi], dtype=np.float64) - mu_tr[None, :]
        if kind == "center":
            z = xc
        elif kind == "abtt":
            z = xc - (xc @ U_k) @ U_k.T
        elif kind == "pca":
            z = xc @ U_k
        elif kind == "pcaw":
            z = (xc @ U_k) * inv_sqrt_eigvals[None, :]
        else:
            raise ValueError(f"Unexpected transform kind: {kind!r}")
        norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        z /= norms
        dst[lo:hi] = z.astype(np.float16)

    dst.flush()
    del dst
    os.replace(tmp_path, dst_path)


def prepare_preprocessed_splits(
    modes: list[str],
    recompute: bool = False,
    whiten_eps: float = 1e-6,
) -> dict[str, tuple[Path, Path]]:
    """Ensure cached zero-leakage float16 preprocessed splits exist for all requested modes."""
    tr_raw, te_raw, _ = _raw_paths()
    need_modes: list[str] = []
    paths_by_mode: dict[str, tuple[Path, Path]] = {}
    parsed = {mode: _parse_mode(mode) for mode in modes}

    for mode in modes:
        tr_p, te_p = _preprocessed_paths(mode)
        paths_by_mode[mode] = (tr_p, te_p)
        if mode != "raw" and (recompute or not tr_p.exists() or not te_p.exists()):
            need_modes.append(mode)

    if not need_modes:
        return paths_by_mode

    max_k = max(parsed[m][1] for m in need_modes)
    t0 = time.perf_counter()
    print(f"[Prep] Fitting training mean & top-{max_k} PCs on {tr_raw.name}...", flush=True)
    mu_tr, eigvals_top, U_top, total_var = _fit_train_center_and_pcs(tr_raw, max_k=max_k)
    print(f"[Prep] Train stats computed in {time.perf_counter() - t0:.1f}s.", flush=True)

    for mode in need_modes:
        tr_p, te_p = paths_by_mode[mode]
        kind, k = parsed[mode]
        U_k = None if k == 0 else U_top[:, :k]
        inv_sqrt = (
            1.0 / np.sqrt(eigvals_top[:k] + float(whiten_eps))
            if kind == "pcaw"
            else None
        )
        t_m = time.perf_counter()
        _transform_and_cache(tr_raw, tr_p, mu_tr, kind=kind, U_k=U_k, inv_sqrt_eigvals=inv_sqrt)
        _transform_and_cache(te_raw, te_p, mu_tr, kind=kind, U_k=U_k, inv_sqrt_eigvals=inv_sqrt)
        extra = ""
        if kind in ("pca", "pcaw") and total_var > 0.0:
            var_ratio = float(eigvals_top[:k].sum() / total_var)
            extra = f" (d={k}, train var_explained={100.0 * var_ratio:.1f}%)"
        print(
            f"[Prep] Cached {mode} train/test f16 memmaps{extra} in {time.perf_counter() - t_m:.1f}s.",
            flush=True,
        )

    return paths_by_mode


def run_geometry_diagnostic(modes: list[str], paths_by_mode: dict[str, tuple[Path, Path]]) -> list[dict]:
    """Measure global anisotropy and per-class resultant lengths / MLE kappas on test split."""
    _, _, y_te_path = _raw_paths()
    y_te = np.load(y_te_path)
    classes = np.unique(y_te)
    rng = np.random.default_rng(42)
    pair_idx = rng.choice(len(y_te), size=min(2000, len(y_te)), replace=False)

    print("\n" + "=" * 105)
    print("GEOMETRY & CLASS-SPREAD DIAGNOSTIC (BGE-base test split, unit-normalized)")
    print("=" * 105)
    print(
        f"{'mode':<9} | {'dim':>4} | {'R_global':>8} | {'pair_cos':>8} | "
        f"{'R_k (min / med / max)':<23} | {'kappa_MLE (min / med / max)':<27} | {'Rmax/Rmin':>9}"
    )
    print("-" * 105)

    records = []
    for mode in modes:
        _, te_p = paths_by_mode[mode]
        X_te = np.asarray(np.load(te_p, mmap_mode="r"), dtype=np.float64)
        norms = np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-12)
        X_u = X_te / norms
        dim = int(X_u.shape[1])

        R_global = float(np.linalg.norm(X_u.mean(axis=0)))
        X_sub = X_u[pair_idx]
        gram = X_sub @ X_sub.T
        n_sub = X_sub.shape[0]
        mean_pair_cos = float((gram.sum() - np.trace(gram)) / (n_sub * (n_sub - 1)))

        R_k = np.array([np.linalg.norm(X_u[y_te == c].mean(axis=0)) for c in classes], dtype=np.float64)
        k_mle = np.asarray(_inv_A_p(dim, R_k), dtype=np.float64)
        ratio = float(R_k.max() / max(R_k.min(), 1e-12))

        r_str = f"{R_k.min():.3f} / {np.median(R_k):.3f} / {R_k.max():.3f}"
        k_str = f"{k_mle.min():.1f} / {np.median(k_mle):.1f} / {k_mle.max():.1f}"
        print(
            f"{mode:<9} | {dim:4d} | {R_global:8.4f} | {mean_pair_cos:8.4f} | "
            f"{r_str:<23} | {k_str:<27} | {ratio:9.2f}"
        )
        records.append(
            dict(
                mode=mode,
                dim=dim,
                R_global=R_global,
                mean_pair_cos=mean_pair_cos,
                R_k_min=float(R_k.min()),
                R_k_med=float(np.median(R_k)),
                R_k_max=float(R_k.max()),
                R_max_over_R_min=ratio,
                kappa_mle_min=float(k_mle.min()),
                kappa_mle_med=float(np.median(k_mle)),
                kappa_mle_max=float(k_mle.max()),
                R_k=R_k.tolist(),
                kappa_mle=k_mle.tolist(),
            )
        )
        del X_te, X_u
        gc.collect()
    print("=" * 105 + "\n", flush=True)
    return records


def _extract_elbo_trace(model, X_eval: np.ndarray | None = None) -> tuple[float, list[dict[str, float | int]]]:
    """Return (final_elbo, trace) from elbo_history, with scalar/method fallback when elbo_every=0."""
    for attr in _ELBO_TRACE_ATTRS:
        hist = getattr(model, attr, None)
        if hist is not None and len(hist) > 0:
            trace = []
            for idx_h, entry in enumerate(hist):
                if isinstance(entry, (tuple, list)) and len(entry) >= 3:
                    it, L, t = entry[0], entry[1], entry[2]
                elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                    it, L, t = entry[0], entry[1], float("nan")
                else:
                    it, L, t = idx_h + 1, entry, float("nan")
                L_f = _to_finite_float(L)
                if L_f is not None:
                    trace.append(
                        {
                            "iter": int(it),
                            "elbo": L_f,
                            "elapsed_s": float(t) if _to_finite_float(t) is not None else float("nan"),
                        }
                    )
            if trace:
                return float(trace[-1]["elbo"]), trace

    for attr in _ELBO_SCALAR_ATTRS:
        val = getattr(model, attr, None)
        if not callable(val):
            f = _to_finite_float(val)
            if f is not None:
                return f, []

    for mname in _ELBO_METHODS:
        fn = getattr(model, mname, None)
        if not callable(fn):
            continue
        call_attempts = [()] if X_eval is None else [(X_eval,), ()]
        for args in call_attempts:
            try:
                f = _to_finite_float(fn(*args))
                if f is not None:
                    return f, []
            except TypeError:
                continue
            except Exception:
                break

    return float("nan"), []


def _extract_log_weights(model, n_comp: int) -> np.ndarray:
    """Best-effort extraction of log mixture weights (length n_comp) for responsibility fallback."""
    for name in ("expected_weights", "mixture_weights", "weights"):
        attr = getattr(model, name, None)
        try:
            w = attr() if callable(attr) else attr
        except Exception:
            w = None
        if w is not None:
            w_arr = np.asarray(w, dtype=np.float64).ravel()
            if w_arr.size == n_comp and np.all(np.isfinite(w_arr)):
                w_arr = np.maximum(w_arr, 1e-300)
                return np.log(w_arr / w_arr.sum())

    for name in ("weights_", "pi_hat", "w_hat", "eta_hat"):
        w = getattr(model, name, None)
        if w is not None:
            w_arr = np.asarray(w, dtype=np.float64).ravel()
            if w_arr.size == n_comp and np.all(np.isfinite(w_arr)):
                w_arr = np.maximum(w_arr, 1e-300)
                return np.log(w_arr / w_arr.sum())

    # DP stick-breaking fallback
    for a_name, b_name in (("gamma1", "gamma2"), ("a_v", "b_v"), ("v_a", "v_b")):
        a_v = getattr(model, a_name, None)
        b_v = getattr(model, b_name, None)
        if a_v is not None and b_v is not None:
            a_arr = np.asarray(a_v, dtype=np.float64).ravel()
            b_arr = np.asarray(b_v, dtype=np.float64).ravel()
            if a_arr.size >= n_comp - 1 and b_arr.size >= n_comp - 1:
                ev = a_arr[: n_comp - 1] / np.maximum(a_arr[: n_comp - 1] + b_arr[: n_comp - 1], 1e-12)
                w = np.empty(n_comp, dtype=np.float64)
                rem = 1.0
                for k in range(n_comp - 1):
                    w[k] = rem * ev[k]
                    rem *= 1.0 - ev[k]
                w[-1] = max(rem, 1e-300)
                w = np.maximum(w, 1e-300)
                return np.log(w / w.sum())

    # Shared-Dirichlet MFM / SFM Dirichlet-parameter fallback
    for a_name in ("a_hat", "alpha_hat", "a"):
        a_v = getattr(model, a_name, None)
        if a_v is not None:
            a_arr = np.asarray(a_v, dtype=np.float64).ravel()
            if a_arr.size == n_comp and np.all(np.isfinite(a_arr)) and np.all(a_arr > 0):
                pi_k = None
                for pk_name in ("pi_K", "q_K", "pi_k", "qK"):
                    cand = getattr(model, pk_name, None)
                    if cand is not None:
                        c_arr = np.asarray(cand, dtype=np.float64).ravel()
                        if c_arr.size == n_comp:
                            pi_k = c_arr / max(float(c_arr.sum()), 1e-12)
                            break
                if pi_k is not None:
                    cum_a = np.cumsum(a_arr)
                    rev_ratio = np.cumsum((pi_k / np.maximum(cum_a, 1e-12))[::-1])[::-1]
                    w = np.maximum(a_arr * rev_ratio, 1e-300)
                else:
                    w = np.maximum(a_arr, 1e-300)
                return np.log(w / w.sum())

    return np.zeros(n_comp, dtype=np.float64)


def _get_responsibilities(model, X_sub: np.ndarray) -> np.ndarray | None:
    """Return (n_sub, K) posterior responsibility matrix q(S_n = k) on X_sub."""
    n_sub = X_sub.shape[0]
    for mname in _RESP_METHODS:
        fn = getattr(model, mname, None)
        if not callable(fn):
            continue
        try:
            res = fn(X_sub)
        except Exception:
            continue
        if isinstance(res, tuple):
            res = res[0]
        arr = np.asarray(res, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == n_sub and np.all(np.isfinite(arr)):
            row_sums = arr.sum(axis=1, keepdims=True)
            if np.all(arr >= -1e-9) and np.all(row_sums > 0):
                arr = np.maximum(arr, 0.0)
                return arr / arr.sum(axis=1, keepdims=True)

    # Read-only fallback via VonMisesFisherAtoms._expected_log_lik
    ell_fn = getattr(model, "_expected_log_lik", None)
    if callable(ell_fn):
        try:
            ell = np.asarray(ell_fn(X_sub), dtype=np.float64)
            if ell.ndim == 2 and ell.shape[0] == n_sub and np.all(np.isfinite(ell)):
                log_w = _extract_log_weights(model, ell.shape[1])
                logits = ell + log_w[None, :]
                log_r = logits - logsumexp(logits, axis=1, keepdims=True)
                return np.exp(log_r)
        except Exception:
            pass

    return None


def _cosine_davies_bouldin_and_overlap(X_u: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute spherical Cosine Davies-Bouldin Index (lower=better) and max pairwise centroid cosine."""
    uniq = np.unique(labels)
    k_act = len(uniq)
    if k_act < 2:
        return float("nan"), float("nan")

    centroids = np.empty((k_act, X_u.shape[1]), dtype=np.float64)
    scatters = np.empty(k_act, dtype=np.float64)
    for j, c in enumerate(uniq):
        Xc = X_u[labels == c]
        mean_vec = Xc.mean(axis=0)
        R_c = float(np.linalg.norm(mean_vec))
        if R_c > 1e-12:
            mu_c = mean_vec / R_c
            scatters[j] = max(1.0 - R_c, 0.0)
        else:
            mu_c = np.zeros_like(mean_vec)
            mu_c[0] = 1.0
            scatters[j] = 1.0
        centroids[j] = mu_c

    cos_mat = np.clip(centroids @ centroids.T, -1.0, 1.0)
    dist_mat = np.maximum(1.0 - cos_mat, 1e-12)
    np.fill_diagonal(dist_mat, np.inf)
    ratio_mat = (scatters[:, None] + scatters[None, :]) / dist_mat
    np.fill_diagonal(ratio_mat, -np.inf)
    dbi = float(np.mean(np.max(ratio_mat, axis=1)))

    off_diag = cos_mat[~np.eye(k_act, dtype=bool)]
    max_cent_cos = float(np.max(off_diag)) if off_diag.size > 0 else float("nan")
    return dbi, max_cent_cos


def _compute_unsupervised_diagnostics(
    model,
    X_tr_sub: np.ndarray,
    X_tr_u: np.ndarray,
    D_cos: np.ndarray,
    final_elbo: float,
    n_train: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute zero-leakage unsupervised clustering diagnostics on a fixed training subsample."""
    z_tr = _chunked_assign(model, X_tr_sub, chunk_size=min(10000, len(X_tr_sub)))
    _, counts = np.unique(z_tr, return_counts=True)
    k_act = int(len(counts))
    probs = counts.astype(np.float64) / float(len(z_tr))
    k_eff = float(np.exp(-np.sum(probs * np.log(np.maximum(probs, 1e-300)))))
    min_frac = float(probs.min()) if probs.size > 0 else float("nan")

    if 2 <= k_act < len(z_tr):
        cos_sil = float(silhouette_score(D_cos, z_tr, metric="precomputed"))
        sph_ch = float(calinski_harabasz_score(X_tr_u, z_tr))
        cos_dbi, max_cent_cos = _cosine_davies_bouldin_and_overlap(X_tr_u, z_tr)
    else:
        cos_sil = float("nan")
        sph_ch = float("nan")
        cos_dbi = float("nan")
        max_cent_cos = float("nan")

    resp = _get_responsibilities(model, X_tr_sub)
    if resp is not None:
        h_obs = -np.sum(resp * np.log(np.maximum(resp, 1e-300)), axis=1)
        h_alloc = float(np.mean(h_obs))
    else:
        h_alloc = float("nan")

    if np.isfinite(final_elbo) and np.isfinite(h_alloc):
        icl = float(final_elbo - float(n_train) * h_alloc)
        icl_per_obs = float(icl / float(n_train))
    else:
        icl = float("nan")
        icl_per_obs = float("nan")

    diag = dict(
        CosSil=cos_sil,
        CosDBI=cos_dbi,
        SphCH=sph_ch,
        MaxCentCos=max_cent_cos,
        K_eff=k_eff,
        MinFrac=min_frac,
        H_alloc=h_alloc,
        ICL=icl,
        ICL_per_obs=icl_per_obs,
    )
    return diag, z_tr


def _mean_pairwise_ari(partitions: list[np.ndarray]) -> float:
    """Mean pairwise ARI across independent seeds on identical training subsample indices."""
    m = len(partitions)
    if m < 2:
        return float("nan")
    scores = []
    for i in range(m):
        for j in range(i + 1, m):
            scores.append(float(adjusted_rand_score(partitions[i], partitions[j])))
    return float(np.mean(scores))


def _dbpedia14_diag_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "4"

    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    db_tr = np.load(cfg["tr_path"], mmap_mode="r")
    db_te = np.load(cfg["te_path"], mmap_mode="r")
    y_db = np.load(cfg["y_te_path"])
    sub_idx = _stratified_subset(y_db, 10000, seed=42)
    db_te_10k = np.asarray(db_te[sub_idx], dtype=np.float32)

    # Fixed, zero-leakage training subsample shared across all seeds & methods
    n_train = int(db_tr.shape[0])
    diag_n = min(int(cfg["diag_size"]), n_train)
    diag_rng = np.random.default_rng(12345)
    tr_sub_idx = np.sort(diag_rng.choice(n_train, size=diag_n, replace=False))
    db_tr_sub = np.asarray(db_tr[tr_sub_idx], dtype=np.float32)
    X_tr_u = np.asarray(db_tr_sub, dtype=np.float64)
    X_tr_u /= np.maximum(np.linalg.norm(X_tr_u, axis=1, keepdims=True), 1e-12)
    D_cos = np.clip(1.0 - X_tr_u @ X_tr_u.T, 0.0, 2.0)
    D_cos = 0.5 * (D_cos + D_cos.T)
    np.fill_diagonal(D_cos, 0.0)

    T = cfg["T"]
    K_true = cfg["K_true"]
    a0, b0 = cfg["a0"], cfg["b0"]
    common = dict(
        init=cfg["init"],
        init_size=cfg["init_size"],
        kappa=float(cfg["kappa"]),
        learn_shared_kappa=bool(cfg["learn_shared_kappa"]),
        kappa_max=float(cfg["kappa_max"]),
        normalize_input=True,
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=int(cfg["elbo_every"]),
        elbo_size=cfg["elbo_size"],
        n_restarts=cfg["restarts"],
        verbose=False,
    )

    all_builders = {
        "DP": ("DP", lambda: DPMixtureSVI_vMF(db_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_vMF(db_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_vMF(db_tr, T=T, alpha0=1.0 * T, **common)),
        "MFM": ("MFM", lambda: TiedMFM_vMF(db_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
    }
    req_methods = tuple(cfg.get("methods", METHODS))
    builders = {k: all_builders[k] for k in req_methods if k in all_builders}

    out = dict(
        mode=cfg["mode"],
        dim=int(db_tr.shape[1]),
        kappa_label=cfg["kappa_label"],
        kappa=float(cfg["kappa"]),
        learn_shared_kappa=bool(cfg["learn_shared_kappa"]),
        seed_idx=idx + 1,
        seed=seed,
        K_true=K_true,
    )
    tr_partitions: dict[str, np.ndarray] = {}

    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = fn().fit(**fit_kw)
        dt = time.perf_counter() - mt0
        kp, km = _eval_kplus(m, kind, db_te_10k)
        z = _chunked_assign(m, db_te, chunk_size=10000)
        final_elbo, elbo_trace = _extract_elbo_trace(m, X_eval=db_tr_sub)
        diag, z_tr = _compute_unsupervised_diagnostics(
            m, db_tr_sub, X_tr_u, D_cos, final_elbo=final_elbo, n_train=n_train
        )
        tr_partitions[key] = z_tr

        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_db, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_db, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_db, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(db_te_10k))
        out[f"{key}_ELBO"] = final_elbo
        out[f"{key}_ELBO_trace"] = elbo_trace
        for d_name, d_val in diag.items():
            out[f"{key}_{d_name}"] = float(d_val)
        out[f"{key}_time"] = float(dt)
        if cfg["learn_shared_kappa"]:
            out[f"{key}_khat"] = float(m.kappa_hat[0])
        del m
        gc.collect()

    out["time_s"] = time.perf_counter() - t0
    return out, tr_partitions


def _nanmean_std(vals: np.ndarray) -> tuple[float, float]:
    valid = vals[np.isfinite(vals)]
    if valid.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid))


def _summarize_condition(
    mode: str,
    kappa_label: str,
    kappa_val: float,
    learn_shared_kappa: bool,
    rows: list[dict],
    parts_by_method: dict[str, list[np.ndarray]],
    methods: tuple[str, ...] = METHODS,
) -> dict:
    df = pd.DataFrame(rows)
    rec = dict(
        mode=mode,
        dim=int(df["dim"].iloc[0]),
        kappa_label=kappa_label,
        kappa=float(kappa_val),
        learn_shared_kappa=learn_shared_kappa,
        n_seeds=len(df),
    )
    for m in methods:
        kp = df[f"{m}_Kplus"].to_numpy(float)
        ari = df[f"{m}_ARI"].to_numpy(float)
        ami = df[f"{m}_AMI"].to_numpy(float)
        nmi = df[f"{m}_NMI"].to_numpy(float)
        pll = df[f"{m}_PLL"].to_numpy(float)
        elbo_m, elbo_s = _nanmean_std(df[f"{m}_ELBO"].to_numpy(float))
        icl_m, icl_s = _nanmean_std(df[f"{m}_ICL"].to_numpy(float))
        icl_po_m, _ = _nanmean_std(df[f"{m}_ICL_per_obs"].to_numpy(float))
        h_m, _ = _nanmean_std(df[f"{m}_H_alloc"].to_numpy(float))
        sil_m, sil_s = _nanmean_std(df[f"{m}_CosSil"].to_numpy(float))
        dbi_m, dbi_s = _nanmean_std(df[f"{m}_CosDBI"].to_numpy(float))
        ch_m, _ = _nanmean_std(df[f"{m}_SphCH"].to_numpy(float))
        mcc_m, _ = _nanmean_std(df[f"{m}_MaxCentCos"].to_numpy(float))
        keff_m, _ = _nanmean_std(df[f"{m}_K_eff"].to_numpy(float))
        minf_m, _ = _nanmean_std(df[f"{m}_MinFrac"].to_numpy(float))
        ex = df[f"{m}_exact"].to_numpy(float)
        tm = df[f"{m}_time"].to_numpy(float)

        rec[f"{m}_Kplus"] = float(np.mean(kp))
        rec[f"{m}_Kplus_sd"] = float(np.std(kp))
        rec[f"{m}_ARI"] = float(np.mean(ari))
        rec[f"{m}_ARI_sd"] = float(np.std(ari))
        rec[f"{m}_AMI"] = float(np.mean(ami))
        rec[f"{m}_NMI"] = float(np.mean(nmi))
        rec[f"{m}_PLL"] = float(np.mean(pll))
        rec[f"{m}_ELBO"] = elbo_m
        rec[f"{m}_ELBO_sd"] = elbo_s
        rec[f"{m}_ICL"] = icl_m
        rec[f"{m}_ICL_sd"] = icl_s
        rec[f"{m}_ICL_per_obs"] = icl_po_m
        rec[f"{m}_H_alloc"] = h_m
        rec[f"{m}_CosSil"] = sil_m
        rec[f"{m}_CosSil_sd"] = sil_s
        rec[f"{m}_CosDBI"] = dbi_m
        rec[f"{m}_CosDBI_sd"] = dbi_s
        rec[f"{m}_SphCH"] = ch_m
        rec[f"{m}_MaxCentCos"] = mcc_m
        rec[f"{m}_K_eff"] = keff_m
        rec[f"{m}_MinFrac"] = minf_m
        rec[f"{m}_StabARI"] = _mean_pairwise_ari(parts_by_method.get(m, []))
        rec[f"{m}_exact"] = float(np.mean(ex))
        rec[f"{m}_time"] = float(np.mean(tm))
        if learn_shared_kappa and f"{m}_khat" in df.columns:
            rec[f"{m}_khat"] = float(np.mean(df[f"{m}_khat"].to_numpy(float)))

    rec["MFM_vs_SFM01_Kdiff"] = rec["MFM_Kplus"] - rec["SFM01_Kplus"]
    rec["MFM_vs_DP_ARIdiff"] = rec["MFM_ARI"] - rec["DP_ARI"]
    return rec


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--modes",
        nargs="+",
        #default=["center", "pca16", "pca32", "pca64", "pcaw16", "pcaw32", "pcaw64"],
        default=["center"],
        help="Preprocessing modes: raw, center, abtt<m>, pca<d> (unwhitened), pcaw<d> (whitened)",
    )
    ap.add_argument("--kappas", nargs="*", type=float, default=[5.0, 8.0, 10.0, 15.0, 20.0, 25.0])
    ap.add_argument(
        "--whiten-eps",
        type=float,
        default=1e-6,
        help="Eigenvalue stabilizer for pcaw<d> whitening",
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--T", type=int, default=50)
    ap.add_argument("--n-iter", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--init-size", type=int, default=5000)
    ap.add_argument(
        "--diag-size",
        type=int,
        default=5000,
        help="Training subsample size for zero-leakage unsupervised diagnostics (CosSil, CosDBI, SphCH, ICL, StabARI)",
    )
    ap.add_argument(
        "--elbo-every",
        type=int,
        default=0,
        help="Evaluate ELBO every N iterations (1 = full per-iteration trace; 0 = final ELBO only via fallback)",
    )
    ap.add_argument("--elbo-size", type=int, default=15000)
    ap.add_argument(
        "--learn_shared_kappa",
        action="store_true",
        help="also test learn_shared_kappa=True per mode",
    )
    ap.add_argument("--learn-shared-kappa-max", type=float, default=2000.0)
    ap.add_argument("--learn-shared-kappa-init", type=float, default=15.0)
    ap.add_argument(
        "--geometry-only",
        action="store_true",
        help="only compute preprocessing + geometry readout and exit",
    )
    ap.add_argument(
        "--recompute-prep",
        action="store_true",
        help="recompute cached preprocessed float16 files",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help="Subset of methods to evaluate (default: MFM DP SFM01 SFM1)",
    )
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks" / "dbpedia14_vmf_diag"))
    args = ap.parse_args()
    for mode in args.modes:
        _parse_mode(mode)
    if not args.geometry_only and not args.kappas and not args.learn_shared_kappa:
        ap.error("Specify at least one value in --kappas or pass --learn_shared_kappa.")
    return args


def _fmt(val: float, spec: str) -> str:
    return format(val, spec) if np.isfinite(val) else "nan"


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths_by_mode = prepare_preprocessed_splits(
        args.modes,
        recompute=args.recompute_prep,
        whiten_eps=args.whiten_eps,
    )
    geom_records = run_geometry_diagnostic(args.modes, paths_by_mode)
    (out_dir / "geometry.json").write_text(json.dumps(geom_records, indent=2), encoding="utf-8")

    if args.geometry_only:
        print(f"Saved geometry readout to {(out_dir / 'geometry.json').resolve()}")
        return

    _, _, y_te_path = _raw_paths()
    eff_workers = min(int(args.workers), 3)
    seeds = list(range(42, 42 + int(args.seeds)))

    sweep_specs = [(float(k), False, f"k={k:g}") for k in args.kappas]
    if args.learn_shared_kappa:
        sweep_specs.append(
            (
                float(args.learn_shared_kappa_init),
                True,
                f"learn(init={args.learn_shared_kappa_init:g},max={args.learn_shared_kappa_max:g})",
            )
        )

    all_rows = []
    summary_rows = []

    for mode in args.modes:
        tr_p, te_p = paths_by_mode[mode]
        for kappa_val, learn_k, k_label in sweep_specs:
            cfg = dict(
                mode=mode,
                kappa=kappa_val,
                learn_shared_kappa=learn_k,
                kappa_max=float(args.learn_shared_kappa_max),
                kappa_label=k_label,
                methods=tuple(args.methods),
                tr_path=str(tr_p),
                te_path=str(te_p),
                y_te_path=str(y_te_path),
                K_true=14,
                T=int(args.T),
                a0=1.0,
                b0=0.3,
                init="random",
                init_size=int(args.init_size),
                diag_size=int(args.diag_size),
                restarts=int(args.restarts),
                n_iter=int(args.n_iter),
                batch_size=int(args.batch_size),
                elbo_every=int(args.elbo_every),
                elbo_size=int(args.elbo_size),
                tau0=2.0,
                kappa0=0.55,
            )
            tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
            cond_items: list[tuple[dict, dict[str, np.ndarray]]] = []
            print(
                f"[DBPedia-14 vMF] mode={mode}, {k_label}, seeds={len(seeds)}, workers={eff_workers}...",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=eff_workers) as ex:
                for fut in as_completed([ex.submit(_dbpedia14_diag_one_seed, t) for t in tasks]):
                    row, tr_parts = fut.result()
                    cond_items.append((row, tr_parts))
                    khat_msg = (
                        f" khat={row['MFM_khat']:.1f}/{row['DP_khat']:.1f}"
                        if learn_k
                        else ""
                    )
                    print(
                        f"  seed {row['seed_idx']}/{len(seeds)} ({row['time_s']:.0f}s): "
                        f"MFM K+={row['MFM_Kplus']:.2f} ARI={row['MFM_ARI']:.3f} "
                        f"Sil={_fmt(row['MFM_CosSil'], '.3f')} DBI={_fmt(row['MFM_CosDBI'], '.2f')} "
                        f"ICL/N={_fmt(row['MFM_ICL_per_obs'], '.2f')} H={_fmt(row['MFM_H_alloc'], '.3f')}{khat_msg} | "
                        f"DP K+={row['DP_Kplus']:.2f} ARI={row['DP_ARI']:.3f} Sil={_fmt(row['DP_CosSil'], '.3f')} | "
                        f"SFM01 K+={row['SFM01_Kplus']:.2f} ARI={row['SFM01_ARI']:.3f} Sil={_fmt(row['SFM01_CosSil'], '.3f')}",
                        flush=True,
                    )
            cond_items.sort(key=lambda item: item[0]["seed_idx"])
            cond_rows = [item[0] for item in cond_items]
            parts_by_method = {
                m: [item[1][m] for item in cond_items]
                for m in args.methods
            }
            all_rows.extend(cond_rows)
            summary_rows.append(
                _summarize_condition(
                    mode, k_label, kappa_val, learn_k, cond_rows, parts_by_method,
                    methods=tuple(args.methods),
                )
            )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")

    # Per-method unsupervised kappa* selection via peak CosSil
    sel_rows = []
    for mode in args.modes:
        sub_m = df_sum[(df_sum["mode"] == mode) & (~df_sum["learn_shared_kappa"])]
        for m in args.methods:
            col = f"{m}_CosSil"
            if col not in sub_m.columns:
                continue
            valid = sub_m[np.isfinite(sub_m[col])]
            if valid.empty:
                continue
            best_r = valid.loc[valid[col].idxmax()]
            kp_m = float(best_r[f"{m}_Kplus"])
            sel_rows.append(
                dict(
                    mode=mode,
                    method=m,
                    kappa_star=float(best_r["kappa"]),
                    kappa_label=str(best_r["kappa_label"]),
                    CosSil=float(best_r[f"{m}_CosSil"]),
                    CosSil_sd=float(best_r[f"{m}_CosSil_sd"]),
                    StabARI=float(best_r[f"{m}_StabARI"]),
                    E_K_plus=kp_m,
                    E_K_plus_sd=float(best_r[f"{m}_Kplus_sd"]),
                    MAE=float(abs(kp_m - 14.0)),
                    ARI=float(best_r[f"{m}_ARI"]),
                    ARI_sd=float(best_r[f"{m}_ARI_sd"]),
                    AMI=float(best_r[f"{m}_AMI"]),
                )
            )
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(out_dir / "per_method_selection.csv", index=False, float_format="%.6f")

    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                geometry=geom_records,
                summary=summary_rows,
                per_method_selection=sel_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 140)
    print("DBPedia-14 vMF DIAGNOSTIC SUMMARY (K_true = 14)")
    print("=" * 140)
    for _, r in df_sum.iterrows():
        khat_str = f" khat={r['MFM_khat']:5.1f}" if r["learn_shared_kappa"] and "MFM_khat" in r else ""
        if "MFM_Kplus" in r:
            print(
                f"{r['mode']:<9} {r['kappa_label']:<22} | "
                f"MFM K+={r['MFM_Kplus']:5.2f}±{r['MFM_Kplus_sd']:.2f} ARI={r['MFM_ARI']:.3f} "
                f"Sil={_fmt(r['MFM_CosSil'], '.3f')} DBI={_fmt(r['MFM_CosDBI'], '.2f')} "
                f"CH={_fmt(r['MFM_SphCH'], '.0f')} MaxCos={_fmt(r['MFM_MaxCentCos'], '.2f')} "
                f"ICL/N={_fmt(r['MFM_ICL_per_obs'], '.2f')} H={_fmt(r['MFM_H_alloc'], '.3f')} "
                f"Stab={_fmt(r['MFM_StabARI'], '.3f')}{khat_str}"
            )
        parts = []
        if "DP_Kplus" in r:
            parts.append(
                f"DP  K+={r['DP_Kplus']:5.2f} ARI={r['DP_ARI']:.3f} Sil={_fmt(r['DP_CosSil'], '.3f')} "
                f"DBI={_fmt(r['DP_CosDBI'], '.2f')} ICL/N={_fmt(r['DP_ICL_per_obs'], '.2f')} "
                f"Stab={_fmt(r['DP_StabARI'], '.3f')}"
            )
        if "SFM01_Kplus" in r:
            parts.append(
                f"SFM01 K+={r['SFM01_Kplus']:5.2f} ARI={r['SFM01_ARI']:.3f} Sil={_fmt(r['SFM01_CosSil'], '.3f')} "
                f"DBI={_fmt(r['SFM01_CosDBI'], '.2f')} ICL/N={_fmt(r['SFM01_ICL_per_obs'], '.2f')} "
                f"Stab={_fmt(r['SFM01_StabARI'], '.3f')}"
            )
        if parts:
            print(f"{'':<32} | " + " || ".join(parts))
    print("\nPER-METHOD UNSUPERVISED KAPPA* SELECTION (argmax CosSil)")
    print("-" * 105)
    for _, sr in df_sel.iterrows():
        print(
            f"{sr['mode']:<9} {sr['method']:<6} | kappa*={sr['kappa_star']:5.1f} | "
            f"CosSil={_fmt(sr['CosSil'], '.4f')}±{_fmt(sr['CosSil_sd'], '.4f')} "
            f"StabARI={_fmt(sr['StabARI'], '.3f')} | "
            f"E[K+]={sr['E_K_plus']:5.2f}±{sr['E_K_plus_sd']:.2f} (MAE={sr['MAE']:.2f}) "
            f"ARI={sr['ARI']:.3f}±{sr['ARI_sd']:.3f} AMI={sr['AMI']:.3f}"
        )
    print(f"\nSaved summary: {(out_dir / 'summary.csv').resolve()}")
    print(f"Saved selection: {(out_dir / 'per_method_selection.csv').resolve()}")
    print(f"Saved results: {(out_dir / 'results.json').resolve()}")


if __name__ == "__main__":
    main()